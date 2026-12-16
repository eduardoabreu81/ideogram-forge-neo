# Ideogram for Forge Neo
# Regional LoRA in a generation (the arithmetic is in regional.py): before each sampling, the batch's JSON captions are
# read with their <lora:...> tags; each LoRA tagged only inside elements gets those elements' boxes and text tokens, and
# the linear layers its file touches take its contribution away everywhere else, through forward hooks for the length
# of the batch. The DiT tells this module the layout of each pass ([text | references | picture], or the picture alone
# for Ideogram 4's unconditional pass), so the weights always line up with the sequence. No Forge file and no class is
# changed; release() removes every hook.
#
# Ideogram 4's unconditional model (guidance.py) is a second DiT that Forge's LoRAs never reach: with the LoRA in the
# conditional pass alone, the guidance (7 x cond - 6 x uncond) multiplies its effect by 7, burning the picture and
# overriding the scene. So the prompt's LoRAs are added to that model too, as hooks: a global LoRA whole, a regional one
# inside its boxes.

import logging
import os
import sys
from dataclasses import dataclass, field

import torch

from . import regional, settings

logger = logging.getLogger("forge_ideogram")

INFOTEXT = "Ideogram regional LoRA"
UNCOND = 1
# the assistant header the DiT drops for a prompt with reference pictures (transformer.GENERATION_TOKENS)
HEADER_TOKENS = 3


@dataclass
class Spec:
    name: str
    elements: list[int]
    strength: float
    layers: dict[str, regional.LowRank] = field(default_factory=dict)  # module path under the DiT -> its low rank


@dataclass
class Layout:
    boxes: list  # per element, (top, left, bottom, right) shares, or None without a bbox
    element_tokens: list[list[int]]  # per element, its text tokens in the encoded prompt
    loras: list[list[regional.Mention]]  # per element, the LoRAs tagged in it


class _State:
    def __init__(self):
        self.warned: set[str] = set()
        self.reset()

    def reset(self):
        self.specs: list[Spec] = []
        self.layouts: dict[int, Layout] = {}  # token count of the encoded prompt -> layout
        self.entries: dict[str, list[tuple[int, regional.LowRank]]] = {}
        self.handles: list = []
        self.dit = None
        # the unconditional model's LoRAs: module path -> [(spec index, or -1 for a global LoRA, low rank)]
        self.uncond_entries: dict[str, list[tuple[int, regional.LowRank]]] = {}
        self.uncond_dit = None
        # the pass running: (specs, rows, sequence) weights and the lengths of its parts
        self.weights = None
        self.parts = None  # (text_len, ref_len, image_len)


state = _State()
_LOWRANK: dict = {}
_FAST: dict = {}


def _warn_once(key: str, message: str) -> None:
    if key not in state.warned:
        state.warned.add(key)
        logger.warning(f"[Ideogram] {message}")
        print(f"[Ideogram] {message}")


# ---- the captions and their tokens ----


def _fast(tokenizer):
    """A fast tokenizer reports where each token is in the text; Forge loads the slow one."""
    if getattr(tokenizer, "is_fast", False):
        return tokenizer
    path = tokenizer.name_or_path
    if path not in _FAST:
        from transformers import AutoTokenizer

        _FAST[path] = AutoTokenizer.from_pretrained(path, use_fast=True)
    return _FAST[path]


def encoded(engine, prompt: str):
    """(elements, token count, element tokens) of the caption as the text engine encodes it (tags removed, put in
    Ideogram's form by caption.py), or None when the tokens cannot be located exactly."""
    from .template import TEMPLATE, chat

    stripped = regional.strip_networks(prompt)
    body = engine.prepare(stripped)
    elements = regional.parse_elements(body)
    if elements is None:
        return None
    text = chat(body)
    prefix = TEMPLATE.index("{}") if not body.strip().startswith("<|im_start|>") else 0
    lead = len(body) - len(body.lstrip())
    encoding = _fast(engine.tokenizer.tokenizer)(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoding["input_ids"])
    if ids != list(engine.token_ids(stripped)):
        _warn_once("tokens", "regional LoRA: the prompt's tokens could not be located; LoRAs act in their boxes only, "
                             "not on their text")
        return elements, len(engine.token_ids(stripped)), None
    spans = [(prefix + e.start - lead, prefix + e.end - lead) for e in elements]
    return elements, len(ids), regional.token_spans(encoding["offset_mapping"], spans)


def collect(engine, prompts) -> tuple[dict[int, Layout], set[str]]:
    """The layouts of the batch's captions by token count, and the LoRAs tagged outside any element."""
    layouts: dict[int, Layout] = {}
    global_names: set[str] = set()
    for prompt in dict.fromkeys(prompts):
        tagged = str(prompt or "").strip()
        tagged_elements = regional.parse_elements(tagged)
        if not tagged_elements or not any(e.loras for e in tagged_elements):
            continue
        found = encoded(engine, prompt)
        if found is None:
            continue
        elements, count, tokens = found
        if len(elements) != len(tagged_elements):
            _warn_once("elements", "regional LoRA: the caption changed when its LoRA tags were removed; the LoRAs stay "
                                   "global")
            continue
        layout = Layout([e.box for e in elements], tokens, [e.loras for e in tagged_elements])
        if count in layouts and layouts[count] != layout:
            _warn_once("ambiguous", "regional LoRA: two prompts of the batch have the same length and different "
                                    "captions; the first one is used")
            continue
        layouts[count] = layout
        global_names |= regional.global_names(tagged, tagged_elements)
    return layouts, global_names


# ---- the LoRAs' low-rank layers ----


def _key_map(unet_model) -> dict:
    networks = sys.modules.get("networks")
    keys = getattr(networks, "model_lora_keys_unet", None)
    if keys is None:
        try:
            from backend.patcher.lora import model_lora_keys_unet as keys
        except ImportError:  # reForge
            from comfy.lora import model_lora_keys_unet

            return model_lora_keys_unet(unet_model, {})
    return keys(unet_model)


def _read(filename: str, unet_model) -> dict:
    """The file's layers as the WebUI reads them: model key -> its adapter, whose weights are the matrices."""
    try:
        from backend.patcher.lora import load_lora
        from backend.utils import load_torch_file
    except ImportError:  # reForge
        from comfy.lora import load_lora
        from comfy.utils import load_torch_file
    patches = load_lora(load_torch_file(filename, safe_load=True), _key_map(unet_model))
    return patches[0] if isinstance(patches, tuple) else patches


def _out_features(dit, path: str, parts) -> int:
    try:
        return int(dit.get_submodule(path).weight.shape[0])
    except Exception:  # noqa: BLE001
        return max(lr.up.shape[0] if offset is None else offset[1] + offset[2] for offset, lr in parts)


def lowrank_layers(filename: str, unet_model) -> tuple[dict[str, regional.LowRank], int]:
    """Per module path under the DiT, the LoRA file's plain low-rank pair at strength 1; and how many of its layers are
    not plain LoRA (they stay global)."""
    dit = unet_model.diffusion_model
    stacked = hasattr(dit.layers[0].attention, "qkv") if len(dit.layers) else True
    key = (filename, os.path.getmtime(filename), stacked)
    if key in _LOWRANK:
        return _LOWRANK[key]
    patches = _read(filename, unet_model)
    pieces: dict[str, list] = {}
    skipped = 0
    for model_key, adapter in patches.items():
        name, offset = model_key if isinstance(model_key, tuple) else (model_key, None)
        weights = getattr(adapter, "weights", None)
        if not (isinstance(name, str) and name.startswith("diffusion_model.") and name.endswith(".weight")) \
                or weights is None:
            skipped += 1
            continue
        lr = regional.extract_lowrank(weights)
        if lr is None or (offset is not None and offset[0] != 0):
            skipped += 1
            continue
        pieces.setdefault(name[len("diffusion_model."):-len(".weight")], []).append((offset, lr))
    layers = {path: regional.combine(parts, _out_features(dit, path, parts)) for path, parts in pieces.items()}
    _LOWRANK[key] = (layers, skipped)
    return layers, skipped


def _lora_file(name: str) -> str | None:
    networks = sys.modules.get("networks")
    if networks is None:
        return None
    on_disk = networks.available_network_aliases.get(name) or networks.available_networks.get(name)
    return getattr(on_disk, "filename", None)


def build_specs(layouts: dict[int, Layout], global_names: set[str], unet_model) -> list[Spec]:
    layout = next(iter(layouts.values()))
    per_name: dict[str, tuple[list[int], float]] = {}
    for i, mentioned in enumerate(layout.loras):
        for m in mentioned:
            elements, strength = per_name.get(m.name, ([], 0.0))
            # Forge loads a LoRA once per mention: two mentions are twice its strength
            per_name[m.name] = (elements if i in elements else [*elements, i], strength + m.unet)
    specs = []
    for name, (elements, strength) in per_name.items():
        if name in global_names:
            logger.info(f"[Ideogram] LoRA '{name}' is also outside the boxes: it stays global")
            continue
        if any(layout.boxes[i] is None for i in elements):
            _warn_once(f"nobox:{name}", f"LoRA '{name}' is in an element without a bbox: it stays global")
            continue
        if strength == 0:
            continue
        filename = _lora_file(name)
        if filename is None:
            _warn_once(f"missing:{name}", f"LoRA '{name}' was not found: it stays global")
            continue
        layers, skipped = lowrank_layers(filename, unet_model)
        if skipped:
            _warn_once(f"skipped:{name}", f"LoRA '{name}': {skipped} layer(s) are not plain LoRA and stay global")
        if not layers:
            _warn_once(f"empty:{name}", f"LoRA '{name}' has no layer that can be kept in its box: it stays global")
            continue
        specs.append(Spec(name, elements, strength,
                          {path: regional.LowRank(lr.up, lr.down, lr.scale * strength) for path, lr in layers.items()}))
    return specs


# ---- the forward passes (called by transformer.IdeogramDiT.run) ----


def rows_cond(transformer_options, rows: int) -> list[bool]:
    chunks = (transformer_options or {}).get("cond_or_uncond") or []
    if not chunks or rows % len(chunks):
        return [True] * rows
    per = rows // len(chunks)
    return [chunks[r // per] != UNCOND for r in range(rows)]


def begin(dit, layout, rows: int, transformer_options, device, dtype):
    """Before the blocks of one pass: the weights of its sequence. layout = (text_len, gh, gw, grids) as the DiT packs
    it. Returns whether regional LoRA is active for this pass."""
    if not state.specs or dit not in (state.dit, state.uncond_dit):
        return False
    text_len, gh, gw, grids = layout
    ref_len = sum(rh * rw for rh, rw in grids)
    cond = rows_cond(transformer_options, rows)
    found = state.layouts.get(text_len) or (state.layouts.get(text_len + HEADER_TOKENS) if grids else None)
    if text_len and any(cond) and found is None:
        _warn_once(f"len{text_len}", "regional LoRA: no caption has this prompt's length; the LoRAs act only in their "
                                     "boxes, not on their text")
    boxes = (found or next(iter(state.layouts.values()))).boxes
    tokens = found.element_tokens if found is not None and found.element_tokens is not None else None
    weights = regional.sequence_weights([s.elements for s in state.specs], boxes, tokens, cond, text_len, ref_len,
                                        gh, gw, device)
    state.weights, state.parts = weights.to(dtype), (text_len, ref_len, gh * gw)
    return True


def end() -> None:
    state.weights, state.parts = None, None


# the layers that see one part of the sequence alone, by module path
TEXT_PART, REFERENCE_PART, PICTURE_PART = ("llm_cond_proj",), ("ref_latent_proj",), ("input_proj", "final_layer.linear")


def _weights_for(x: torch.Tensor, path: str):
    """The weights for a layer's input: the part of the sequence the layer sees (the text into llm_cond_proj, the
    references into ref_latent_proj, the picture into input_proj and the final layer, the whole sequence in the
    blocks); None for an input with no token axis (the time modulation), where the LoRA stays whole."""
    weights, parts = state.weights, state.parts
    if weights is None or x.dim() != 3 or x.shape[0] != weights.shape[1]:
        return None
    text_len, ref_len, _ = parts
    if path in TEXT_PART:
        part = weights[..., :text_len]
    elif path in REFERENCE_PART:
        part = weights[..., text_len:text_len + ref_len]
    elif path in PICTURE_PART:
        part = weights[..., text_len + ref_len:]
    else:
        part = weights
    return part if x.shape[1] == part.shape[-1] else None


def _hook(path):
    def subtract(module, inputs, output):
        entries = state.entries.get(path)
        x = inputs[0] if inputs else None
        weights = _weights_for(x, path) if entries and torch.is_tensor(x) else None
        if weights is None:
            return output
        pairs = []
        for i, lr in entries:
            if lr.up.device != x.device or lr.up.dtype != x.dtype:
                moved = lr.to(x.device, x.dtype)
                lr.up, lr.down = moved.up, moved.down
            pairs.append((lr, weights[i]))
        return regional.subtract_outside(output, x, pairs)

    return subtract


def patch(dit, specs: list[Spec], layouts: dict[int, Layout], device=None, dtype=None) -> None:
    release()
    entries: dict[str, list] = {}
    for i, spec in enumerate(specs):
        for path, lr in spec.layers.items():
            entries.setdefault(path, []).append((i, lr))
    missing = 0
    for path in list(entries):
        try:
            module = dit.get_submodule(path)
        except AttributeError:
            missing += 1
            del entries[path]
            continue
        state.handles.append(module.register_forward_hook(_hook(path)))
    if missing:
        _warn_once("paths", f"regional LoRA: {missing} LoRA layer(s) are not in this model and stay global")
    if device is not None:
        for spec in specs:
            for lr in spec.layers.values():
                moved = lr.to(device, dtype or lr.up.dtype)
                lr.up, lr.down = moved.up, moved.down
    state.specs, state.layouts, state.entries, state.dit = specs, layouts, entries, dit


def also(dit) -> None:
    """The same on a second model that has the LoRAs in its weights too (reForge's unconditional model)."""
    for path in state.entries:
        state.handles.append(dit.get_submodule(path).register_forward_hook(_hook(path)))
    state.uncond_dit = dit


def release() -> None:
    for handle in state.handles:
        try:
            handle.remove()
        except Exception:  # noqa: BLE001
            pass
    state.reset()


def describe(specs: list[Spec]) -> str:
    return "; ".join(f"{s.name}: box {'+'.join(str(i + 1) for i in s.elements)}" for s in specs)


def _add_hook(path):
    def add(module, inputs, output):
        entries = state.uncond_entries.get(path)
        x = inputs[0] if inputs else None
        if not entries or not torch.is_tensor(x):
            return output
        weights = _weights_for(x, path) if any(i >= 0 for i, _ in entries) else None
        pairs = []
        for i, lr in entries:
            if lr.up.device != x.device or lr.up.dtype != x.dtype:
                moved = lr.to(x.device, x.dtype)
                lr.up, lr.down = moved.up, moved.down
            pairs.append((lr, None if i < 0 or weights is None else weights[i]))
        return regional.add_weighted(output, x, pairs)

    return add


def mirror_unconditional(p, unet_model, specs: list[Spec]) -> list[str]:
    """Ideogram 4's unconditional model takes the LoRAs of the prompt as well (global ones whole, regional ones in
    their boxes); returns their descriptions."""
    from . import guidance

    dit = unet_model.diffusion_model
    if getattr(dit, "has_references", True) or not settings.unconditional_loras_enabled():
        return []
    weights = guidance.current()
    if weights is None or weights.kind != "model" or weights.dit is None:
        return []
    prompt = (getattr(p, "all_hr_prompts", None) if getattr(p, "is_hr_pass", False) else None) or p.all_prompts
    start = p.iteration * p.batch_size
    prompt = (prompt[start:start + 1] or prompt[:1] or [""])[0]
    strengths: dict[str, float] = {}
    for mention in regional.mentions(prompt):  # Forge loads a LoRA once per mention
        strengths[mention.name] = strengths.get(mention.name, 0.0) + mention.unet
    regional_index = {spec.name: i for i, spec in enumerate(specs)}
    other = weights.dit
    modules = dict(other.named_modules())
    entries: dict[str, list] = {}
    described = []
    for name, strength in strengths.items():
        if name in regional_index:
            index = regional_index[name]
            layers = specs[index].layers
            described.append(f"{name} (box {'+'.join(str(i + 1) for i in specs[index].elements)})")
        else:
            if strength == 0:
                continue
            filename = _lora_file(name)
            if filename is None:
                continue
            found, skipped = lowrank_layers(filename, unet_model)
            if skipped:
                _warn_once(f"uncond-skipped:{name}", f"LoRA '{name}': {skipped} layer(s) are not plain LoRA and do not "
                                                     "reach the unconditional model")
            index = -1
            layers = {path: regional.LowRank(lr.up, lr.down, lr.scale * strength) for path, lr in found.items()}
            described.append(name)
        for path, lr in layers.items():
            if path in modules:
                entries.setdefault(path, []).append((index, lr))
    hook_unconditional(other, entries)
    return described if entries else []


def hook_unconditional(dit, entries: dict[str, list]) -> None:
    """entries: module path -> [(spec index, or -1 for a global LoRA, low rank)] added to that model's outputs."""
    for path in entries:
        state.handles.append(dit.get_submodule(path).register_forward_hook(_add_hook(path)))
    state.uncond_entries, state.uncond_dit = entries, (dit if entries else None)


def prepare(p) -> None:
    """Before each sampling (first pass and Hires fix): the batch's LoRAs tagged only inside elements are kept there,
    and Ideogram 4's unconditional model takes the prompt's LoRAs too."""
    release()
    model = getattr(p, "sd_model", None)
    if not getattr(model, "is_ideogram", False):
        return
    unet = model.forge_objects.unet
    specs: list[Spec] = []
    if settings.regional_lora_enabled() and not getattr(p, "_ad_inner", False):  # ADetailer: boxes no longer line up
        hires = getattr(p, "is_hr_pass", False)
        source = p.all_hr_prompts if hires and getattr(p, "all_hr_prompts", None) else p.all_prompts
        start = p.iteration * p.batch_size
        prompts = source[start:start + p.batch_size] or source
        try:
            layouts, global_names = collect(model.text_engine_ideogram, prompts)
            specs = build_specs(layouts, global_names, unet.model) if layouts else []
            if specs:
                from backend import memory_management

                patch(unet.model.diffusion_model, specs, layouts, memory_management.get_torch_device(),
                      getattr(unet.model, "computation_dtype", None))
                p.extra_generation_params[INFOTEXT] = describe(specs)
                for spec in specs:
                    logger.info(f"[Ideogram] LoRA '{spec.name}' kept in box {[i + 1 for i in spec.elements]} "
                                f"({len(spec.layers)} layers)")
        except Exception:  # noqa: BLE001
            logger.exception("[Ideogram] regional LoRA failed; the LoRAs stay global")
            release()
            specs = []
    try:
        mirrored = mirror_unconditional(p, unet.model, specs)
        if mirrored:
            print(f"[Ideogram] unconditional model with the prompt's LoRAs: {', '.join(mirrored)}")
    except Exception:  # noqa: BLE001
        logger.exception("[Ideogram] the prompt's LoRAs could not reach the unconditional model")
