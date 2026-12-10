# Ideogram for Forge Neo
# Which model a checkpoint is, and its DiT configuration, from tensor shapes alone.
#
# Works on a loaded state dict and on a safetensors header (shapes through shape_of, nothing materialized). Rows are
# read where there is a choice: a quantized file (INT8, GGUF) may pack a weight's columns, never its rows.
#
# Ideogram 4.6 is Ideogram 4 with the reference-picture inputs (ref_latent_proj). Ideogram 4's unconditional model has
# the same keys as the conditional one; guidance.py tells them apart by the file the user picks.

import json
import os
import re
import struct

IMAGE_MODEL = "ideogram"
IDEOGRAM_4, IDEOGRAM_46 = "ideogram4", "ideogram4.6"
HEAD_DIM = 256

IDENTITY = ("embed_image_indicator.weight", "llm_cond_norm.weight", "llm_cond_proj.weight", "t_embedding.mlp_in.weight",
            "adaln_proj.weight", "layers.0.adaln_modulation.weight", "final_layer.linear.weight")
QKV = ("layers.0.attention.qkv.weight", "layers.0.attention.to_q.weight")
FFN = ("layers.0.feed_forward.w1.weight", "layers.0.feed_forward.w13.weight")
REFERENCE = "ref_latent_proj.weight"
# key prefixes a checkpoint's DiT tensors may carry
PREFIXES = ("", "model.diffusion_model.", "diffusion_model.", "transformer.")


def shape_of(value) -> tuple:
    """A tensor's shape, or a safetensors header entry's {"dtype", "shape", "data_offsets"}."""
    if isinstance(value, dict):
        return tuple(value["shape"])
    return tuple(value.shape)


def count_blocks(keys, prefix) -> int:
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.")
    found = {int(m.group(1)) for k in keys if (m := pattern.match(k))}
    return max(found) + 1 if found else 0


def is_ideogram(state_dict, prefix="") -> bool:
    return (all(f"{prefix}{k}" in state_dict for k in IDENTITY)
            and any(f"{prefix}{k}" in state_dict for k in QKV)
            and any(f"{prefix}{k}" in state_dict for k in FFN))


def prefix_of(state_dict) -> str | None:
    return next((p for p in PREFIXES if is_ideogram(state_dict, p)), None)


def kind_of_header(header) -> str | None:
    """IDEOGRAM_46, IDEOGRAM_4, or None when the tensors are not an Ideogram DiT."""
    prefix = prefix_of(header)
    if prefix is None:
        return None
    return IDEOGRAM_46 if f"{prefix}{REFERENCE}" in header else IDEOGRAM_4


def detect(state_dict, prefix="") -> dict | None:
    """The IdeogramDiT keyword arguments for this checkpoint (plus image_model), or None."""
    if not is_ideogram(state_dict, prefix):
        return None

    def has(key):
        return f"{prefix}{key}" in state_dict

    def shape(key):
        return shape_of(state_dict[f"{prefix}{key}"])

    dim = shape("embed_image_indicator.weight")[1]
    stacked_ffn = has("layers.0.feed_forward.w13.weight")
    return {
        "image_model": IMAGE_MODEL,
        "in_channels": shape("final_layer.linear.weight")[0],
        "num_layers": count_blocks(list(state_dict.keys()), f"{prefix}layers."),
        "num_attention_heads": dim // HEAD_DIM,
        "attention_head_dim": HEAD_DIM,
        "intermediate_size": (shape("layers.0.feed_forward.w13.weight")[0] // 2 if stacked_ffn
                              else shape("layers.0.feed_forward.w1.weight")[0]),
        "adaln_dim": shape("adaln_proj.weight")[0],
        "llm_features_dim": shape("llm_cond_norm.weight")[0],
        # 4 x 4 patches of the 32-channel latent: 512 values per reference token; 0 for Ideogram 4
        "ref_in_channels": shape(REFERENCE)[1] if has(REFERENCE) else 0,
        "stacked_qkv": has("layers.0.attention.qkv.weight"),
        "stacked_ffn": stacked_ffn,
    }


# --- safetensors headers, read once per file version

_headers: dict = {}


def _gguf_header(path) -> dict | None:
    """A GGUF file's tensors as header entries ({"shape"} in torch order), through the gguf package Forge ships."""
    try:
        import gguf

        reader = gguf.GGUFReader(str(path), "r")
        return {t.name: {"shape": [int(n) for n in reversed(t.shape.tolist())]} for t in reader.tensors}
    except Exception:  # noqa: BLE001 - no gguf package, or not a GGUF file
        return None


def read_header(path) -> dict | None:
    """The tensor entries of a .safetensors file's header (no __metadata__), or of a .gguf file; None otherwise."""
    try:
        stamp = (str(path), os.path.getmtime(path), os.path.getsize(path))
    except (OSError, TypeError):
        return None
    if stamp not in _headers:
        header = None
        if str(path).lower().endswith((".safetensors", ".sft")):
            try:
                with open(path, "rb") as handle:
                    size = struct.unpack("<Q", handle.read(8))[0]
                    if 0 < size < 256 * 1024 * 1024:
                        header = json.loads(handle.read(size))
                        header.pop("__metadata__", None)
            except (OSError, ValueError, struct.error):
                header = None
        elif str(path).lower().endswith(".gguf"):
            header = _gguf_header(path)
        if len(_headers) > 256:
            _headers.clear()
        _headers[stamp] = header
    return _headers[stamp]


def kind_of_file(path) -> str | None:
    header = read_header(path)
    return kind_of_header(header) if header else None
