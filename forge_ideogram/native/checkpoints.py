# Ideogram for Forge Neo
# What the loader hook checks and converts in the selected files before Forge builds the components.
#
# The DiT runs the Comfy-Org layout (Ideogram's own names): attention.qkv (rows q, k, v) and attention.o. A file in the
# diffusers layout (attention.to_q / to_k / to_v, to_out.0) is brought to it in memory: "o" is a rename; q, k, v are
# stacked into qkv when their rows can be stacked as they are (floating-point weights, or INT8 with one scale per row).
# Otherwise (GGUF, one scale per layer) they stay three projections, which the DiT also runs.

import json
import re

import torch

from .detect import shape_of

ATTENTION = re.compile(r"^(?P<base>(?:.*\.)?layers\.\d+\.attention)\.(?P<part>to_q|to_k|to_v)\.(?P<suffix>.+)$")
ATTENTION_OUT = re.compile(r"^(?P<base>(?:.*\.)?layers\.\d+\.attention)\.to_out\.0\.(?P<suffix>.+)$")
PARTS = ("to_q", "to_k", "to_v")
FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
INT8_FORMAT = "int8_tensorwise"
# ComfyUI's per-block attention kernel choice stored next to INT8 weights: not a weight
DROPPED = (".comfy_attention.config",)

# a Qwen3-VL 8B: 36 language layers of 4096; Forge renames inside its own branch, so the keys are as the file has them
TE_PREFIXES = ("model.language_model.", "model.")
TE_KEY = "layers.35.self_attn.q_proj.weight"
TE_NORM = "layers.0.input_layernorm.weight"
TE_HIDDEN = 4096
MISSING_TE = ("Ideogram needs its Qwen3-VL 8B text encoder: select qwen3vl_8b_fp8_scaled.safetensors (Comfy-Org/"
              "Ideogram-4), qwen3vl_8b_int8_convrot or qwen3vl_8b_bf16 (Ideogram-4.6-dev-Comfy) under VAE / Text "
              "Encoder")
WRONG_TE = ("Ideogram needs the Qwen3-VL 8B text encoder, and the one selected under VAE / Text Encoder is another "
            "model or size: select a qwen3vl_8b_* file")
MISSING_VAE = "Ideogram needs the FLUX.2 autoencoder: select flux2-vae.safetensors under VAE / Text Encoder"


def check_text_encoder(state_dict) -> None:
    if not isinstance(state_dict, dict) or len(state_dict) <= 16:
        raise ValueError(MISSING_TE)
    prefix = next((p for p in TE_PREFIXES if f"{p}{TE_KEY}" in state_dict), None)
    if prefix is None or f"{prefix}{TE_NORM}" not in state_dict:
        raise ValueError(MISSING_TE if prefix is None else WRONG_TE)
    if shape_of(state_dict[f"{prefix}{TE_NORM}"])[0] != TE_HIDDEN:
        raise ValueError(WRONG_TE)


def check_vae(state_dict) -> None:
    if not isinstance(state_dict, dict) or len(state_dict) <= 16:
        raise ValueError(MISSING_VAE)


def _quant_format(tensor) -> dict | None:
    try:
        return json.loads(bytes(tensor.flatten().tolist()))
    except (ValueError, TypeError, RuntimeError):
        return None


def stackable(parts: list[dict]) -> bool:
    """Whether layers (each {suffix: tensor}) become one layer with their rows stacked, without requantizing."""
    suffixes = set(parts[0])
    if "weight" not in suffixes or any(set(p) != suffixes for p in parts):
        return False
    if any(type(t) is not torch.Tensor for p in parts for t in p.values()):  # GGUF and other wrapped weights
        return False
    weights = [p["weight"] for p in parts]
    if any(w.ndim != 2 or w.dtype != weights[0].dtype or w.shape[1] != weights[0].shape[1] for w in weights):
        return False
    if "comfy_quant" in suffixes:
        conf = _quant_format(parts[0]["comfy_quant"])
        if conf is None or conf.get("format") != INT8_FORMAT or weights[0].dtype != torch.int8:
            return False
        if "weight_scale" not in suffixes or any(not torch.equal(p["comfy_quant"], parts[0]["comfy_quant"])
                                                 for p in parts):
            return False
        if any(p["weight_scale"].numel() != p["weight"].shape[0] or p["weight"].shape[0] == 1 for p in parts):
            return False
        allowed = {"weight", "bias", "comfy_quant", "weight_scale"}
    else:
        if weights[0].dtype not in FLOATS:
            return False
        allowed = {"weight", "bias"}
    return suffixes <= allowed


def _stack(parts: list[dict]) -> dict:
    out = {}
    for suffix in parts[0]:
        if suffix == "comfy_quant":
            out[suffix] = parts[0][suffix]
        elif suffix == "weight_scale":
            out[suffix] = torch.cat([p[suffix].reshape(-1, 1) for p in parts], dim=0)
        else:
            out[suffix] = torch.cat([p[suffix] for p in parts], dim=0)
    return out


def to_native_layout(state_dict: dict) -> dict:
    """Bring a DiT state dict to the layout the DiT runs, in place. Returns {"stacked_qkv": bool}: whether the
    attention ends up as one qkv per block."""
    for key in [k for k in state_dict if k.endswith(DROPPED)]:
        del state_dict[key]
    for key in [k for k in state_dict if ATTENTION_OUT.match(k)]:
        m = ATTENTION_OUT.match(key)
        state_dict[f"{m['base']}.o.{m['suffix']}"] = state_dict.pop(key)

    if any(k.endswith(".attention.qkv.weight") for k in state_dict):
        return {"stacked_qkv": True}
    groups: dict = {}
    for key in state_dict:
        if (m := ATTENTION.match(key)):
            groups.setdefault(m["base"], {}).setdefault(m["part"], {})[m["suffix"]] = key
    if not groups:
        return {"stacked_qkv": True}
    for group in groups.values():
        if set(group) != set(PARTS) or not stackable([{s: state_dict[k] for s, k in group[p].items()}
                                                      for p in PARTS]):
            return {"stacked_qkv": False}
    for base, group in groups.items():
        stacked = _stack([{s: state_dict.pop(k) for s, k in group[p].items()} for p in PARTS])
        for suffix, tensor in stacked.items():
            state_dict[f"{base}.qkv.{suffix}"] = tensor
    return {"stacked_qkv": True}
