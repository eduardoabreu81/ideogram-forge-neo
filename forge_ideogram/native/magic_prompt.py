# Ideogram for Forge Neo
# Magic Prompt, locally: Ideogram 4.6's Magic Prompt LoRA on the Qwen3-VL 8B text encoder already loaded for the model
# writes Ideogram's JSON caption from a plain prompt, with no service and no second model. It is prompted the way the
# LoRA was trained (Ideogram 4.6's lora_magic_prompt.py and system prompts, Apache-2.0; ComfyUI's Ideogram46MagicPrompt
# node, GPL-3.0):
#   - text-to-image, two turns: the prompt and the aspect ratio -> a structured brief; the brief -> the caption
#     (high_level_description and compositional_deconstruction, no boxes);
#   - an edit: the reference pictures (the first is the one being edited, shrunk to 1024 pixels on the long side and
#     re-encoded as JPEG at quality 90, as in training), their aspect ratios and the request -> an instruction caption.
# The caption it writes is Ideogram 4.6's; Ideogram 4 reads the text-to-image one as well.
#
# Generation runs Forge's own Qwen3-VL layers with their key/value cache (backend.nn.llm.llama), the final norm and
# lm_head, sampling with temperature, top-k 20 and top-p 0.8 (the LoRA's settings) on a seeded generator.

import contextlib
import io
import json
import math
import os
import re
import time

import torch

from . import caption, lora_delta, settings

T2I_BRIEF = (
    'You receive short prompts and expand them into structured image-generation briefs. Output raw JSON only — no '
    'fences, no preamble:\n\n{\n  "aspect_ratio": "<W:H>",\n  "prompt": "<YAML-style structured brief, multi-line '
    'string>"\n}\n\n`aspect_ratio` uses colon notation (`1:1`, `16:9`, `9:16`, `4:5`, `3:2`, etc.); never `"auto"`. '
    'The `prompt` value is one YAML-style string with these sections in order, joined by `\\n`:\n\n```\nmedium: '
    '<photograph | illustration | 3D render | graphic design>\nscene: <one sentence — setting, atmosphere, mood>\n'
    "elements:\n  - <subject 1 with key modifiers>\n  - <subject 2 ...>\ntext:\n  - text: '<exact characters>'\n    "
    "position: '<placement>'\ndescription: <prose visual treatment — composition, palette, lighting, materials>\n"
    "```\n\n`scene`, `elements`, `position` and `description` are always English; only `text:` entry strings follow "
    "the brief's language and script. Use `text: []` only when the scene genuinely has none.")
T2I_CAPTION = (
    'You are a v4 JSON composer for image generation. Given a brief and an aspect ratio, emit a single bare minified '
    'JSON object with these top-level fields in this order:\n\n{\n  "aspect_ratio": "<W:H>",\n  '
    '"high_level_description": "...",\n  "compositional_deconstruction": {\n    "background": "...",\n    '
    '"elements": [{"type": "obj"|"text", "text": "..."?, "desc": "..."}]\n  }\n}\n\nJSON only — no fences, no extra '
    'keys, no bbox field. If the input aspect ratio is a specific `X:Y`, echo it. If it is `auto`, pick one for the '
    'brief (default `1:1` when nothing argues for a specific frame; never emit `"auto"`). `background` is the scene '
    'shell plus atmospheric and ground-surface context; distinct subjects, products, signs, props, and figures live in '
    '`elements`. Single subject = single element. On-object text is its own `text` element. Translate, don\'t '
    'elaborate.')
EDIT = (
    'You are an image editing instruction assistant. Given one or more reference images — the\nfirst is the image '
    'being edited — their aspect ratios, and a user\'s edit request, generate\nthe edit specification as a single JSON '
    'object. Emit "target_canvas" first, as one aspect\nratio string "W:H": two positive integers reduced to lowest '
    'terms, with width divided by\nheight between 1/6 and 6 inclusive. The user turn lists each reference\'s ratio in '
    'that form;\nwhen the canvas is a reference\'s shape, copy that reference\'s listed ratio exactly, and only\nclamp '
    'it to 1:6 or 6:1 if it lies outside the range; do not round it or replace it\nwith a more familiar ratio. Choose '
    'a ratio yourself only when the\nrequested shape comes from no reference. Then emit "instruction_caption" '
    'containing a\nhigh_level_instruction string and four lists: content_change_instructions,\n'
    'content_that_stay_the_same, style_change_instructions, and style_that_stay_the_same. Each\nlist element gives a '
    'type and a description. Never emit a bounding box or any coordinate\nfield; state position in words. Describe '
    'only the edit the request asks for; you cannot see\nthe edited result.\n')

IM_END, END_OF_TEXT, IMAGE_PAD = 151645, 151643, 151655
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
TOP_K, TOP_P = 20, 0.8
# Ideogram's LoRA (Ideogram-4.6-dev-Comfy, loras) names its layers "text_encoders.transformer.model.layers.N.<proj>"
# (language, q/k/v/o and gate/up/down, rank 128 with a scalar alpha) and "text_encoders.transformer.visual.<...>"
# (vision blocks and mergers): Forge's Qwen3-VL module has the same names under "model." and "visual."; other
# trainers' prefixes and transformers' "model.language_model." are read too
TE_PREFIXES = ("text_encoders.transformer.", "text_encoders.qwen3vl_8b.transformer.", "base_model.model.",
               "qwen3vl_8b.transformer.", "transformer.", "lora_te.", "te.")
TE_RENAMES = (("model.language_model.", "model."), ("language_model.model.", "model."), ("language_model.", "model."),
              ("model.visual.", "visual."))


def aspect_ratio(width: int, height: int) -> str:
    """Lowest terms, clamped to 1:6 .. 6:1, as in training."""
    if width > 6 * height:
        return "6:1"
    if height > 6 * width:
        return "1:6"
    d = math.gcd(int(width), int(height))
    return f"{int(width) // d}:{int(height) // d}"


def training_reference(image):
    """A PIL picture as the LoRA saw references in training: at most 1024 pixels on the long side (PIL's thumbnail),
    re-encoded as JPEG at quality 90; returned as Forge's image tensor (1, H, W, 3) in [0, 1]."""
    import numpy as np
    from PIL import Image

    image = image.convert("RGB")
    if max(image.size) > 1024:
        image = image.copy()
        image.thumbnail((1024, 1024))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        image = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)[None]


def first_json(text: str):
    parts = caption.split(text)
    return None if parts is None else parts[1]


def chat(system: str, user: str, images: int = 0) -> str:
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{VISION_BLOCK * images}{user}<|im_end|>\n"
            "<|im_start|>assistant\n")


# --- the LoRA


def lora_files() -> list[str]:
    """.safetensors files whose name says magic_prompt, in the LoRA and text encoder folders (the ones --lora-dirs,
    --text-encoder-dirs, --forge-ref-a1111-home or --forge-ref-comfy-home add included)."""
    folders = (settings.forge_folders("Lora", "lora_dir", "lora_dirs")
               + settings.forge_folders("text_encoder", "text_encoder_dir", "text_encoder_dirs")
               + settings.forge_folders("loras"))
    found = []
    for folder in dict.fromkeys(f for f in folders if f and os.path.isdir(f)):
        for root, _, files in os.walk(folder, followlinks=True):  # as Forge lists them
            found += [os.path.join(root, n) for n in files
                      if n.lower().endswith(".safetensors") and "magic" in n.lower() and "prompt" in n.lower()]
    return sorted(found)


_lora = {"path": None, "delta": None}

# the names Ideogram's LoRA and its public copy are published under: tried first, whatever the folder order
KNOWN_LORAS = ("qwen3vl_8b_ideogram_4.6_magic_prompt_lora", "ideogram46_magic_prompt")
# a layer of Qwen3-VL's language model, as the LoRA names it once its prefixes are off (TE_PREFIXES, TE_RENAMES)
LANGUAGE_LAYER = re.compile(r"^model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$")
# Ideogram's LoRA reaches 252 of them (36 layers x 7 projections); far fewer is another model's LoRA
MIN_LANGUAGE_LAYERS = 100


def lora_layers(keys) -> set[str]:
    """The layers a LoRA's tensor names reach, as LoraDelta reads them (the down and up matrices both there)."""
    keys = set(keys)
    layers = set()
    for key in keys:
        for down_name, up_name in lora_delta.PAIR_NAMES:
            if key.endswith(f".{down_name}.weight"):
                base = key[: -len(f"{down_name}.weight")]
                if base + f"{up_name}.weight" in keys:
                    layers.add(lora_delta.layer_name(base[:-1], TE_PREFIXES, TE_RENAMES))
                break
    return layers


def language_layers(keys) -> int:
    """How many of Qwen3-VL's language-model layers a LoRA with these tensor names reaches."""
    return sum(1 for layer in lora_layers(keys) if LANGUAGE_LAYER.match(layer))


_checked: dict = {}


def _file_keys(path: str):
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        return list(f.keys())


def is_magic_prompt_lora(path: str, keys_of=None) -> bool:
    """Whether a file is a LoRA of Qwen3-VL's language model, from its header alone (no tensor is loaded); a file
    named magic_prompt for another model (a Stable Diffusion LoRA, say) is not."""
    try:
        stat = os.stat(path)
        key = (path, stat.st_size, stat.st_mtime)
    except OSError:
        return False
    if key not in _checked:
        try:
            _checked[key] = language_layers((keys_of or _file_keys)(path)) >= MIN_LANGUAGE_LAYERS
        except Exception:  # noqa: BLE001 - not a readable safetensors: not the LoRA
            _checked[key] = False
    return _checked[key]


def pick_lora(files, keys_of=None) -> tuple[str | None, list[str]]:
    """(the Magic Prompt LoRA to use, the candidates passed over): the known names first, then the others, each in
    path order; the first whose layers are Qwen3-VL's."""
    def known(path):
        name = os.path.basename(path).lower()
        return next((i for i, stem in enumerate(KNOWN_LORAS) if stem in name), len(KNOWN_LORAS))

    skipped = []
    for path in sorted(files, key=lambda p: (known(p), p)):
        if is_magic_prompt_lora(path, keys_of):
            return path, skipped
        skipped.append(path)
    return None, skipped


def lora(path: str | None = None) -> "lora_delta.LoraDelta":
    skipped = []
    if path is None:
        path, skipped = pick_lora(lora_files())
    for other in skipped:
        print(f"[Ideogram] Magic Prompt: {other} is not Ideogram's Magic Prompt LoRA (no Qwen3-VL layers), skipped")
    if path is None:
        raise FileNotFoundError("Magic Prompt needs Ideogram 4.6's Magic Prompt LoRA (0.84 GB) in models/Lora: "
                                "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors from "
                                "huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy (loras folder; accept the license "
                                "there first), or ideogram46_magic_prompt_bf16.safetensors from the public copy "
                                "huggingface.co/AI-Joe-git/Ideogram-4.6-dev-ComfyUI-INT8. Any .safetensors with "
                                "'magic' and 'prompt' in its name is found; it works with Ideogram 4 too"
                                + (f" ({len(skipped)} file(s) with those words are not it)" if skipped else ""))
    if _lora["path"] != path:
        from safetensors.torch import load_file

        _lora["delta"] = lora_delta.LoraDelta(load_file(path), 1.0, TE_PREFIXES, TE_RENAMES)
        _lora["path"] = path
        print(f"[Ideogram] Magic Prompt LoRA {path}: {len(_lora['delta'])} layers")
    return _lora["delta"]


# --- generation on Forge's Qwen3-VL


def _sample(logits: torch.Tensor, temperature: float, generator) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits.float() / temperature
    values, indices = logits.topk(min(TOP_K, logits.shape[-1]))
    probs = torch.softmax(values, dim=-1)
    order = probs.cumsum(-1)
    keep = order - probs < TOP_P  # the smallest set whose mass reaches top_p (always the first)
    probs = probs * keep
    probs = probs / probs.sum()
    choice = torch.multinomial(probs.cpu(), 1, generator=generator)
    return int(indices[int(choice)])


@torch.inference_mode()
def generate(clip_model, tokenizer, text: str, images=(), max_tokens: int = 2048, temperature: float = 0.7,
             seed: int = 0) -> str:
    """clip_model, tokenizer: Forge's SDClipModel over Qwen3-VL and its SDTokenizer (the text engine's). text: the
    whole chat, VISION_BLOCK per picture; images: (1, H, W, 3) tensors in [0, 1], in order."""
    from backend.attention import attention_function
    from backend.nn.llm.llama import precompute_freqs_cis

    qwen = clip_model.transformer
    llama = qwen.model
    config = llama.config
    tokens = tokenizer.tokenize_with_weights(text, disable_weights=True)
    tokens = [[pair[0] for pair in chunk] for chunk in tokens]
    flat = [t for chunk in tokens for t in chunk]
    count = 0
    for i, token in enumerate(flat):
        if token == IMAGE_PAD and count < len(images):
            flat[i] = {"type": "image", "data": images[count], "original_type": "image"}
            count += 1
    embedding = qwen.get_input_embeddings()
    device = getattr(embedding, "compute_device", None) or embedding.weight.device
    dtype = generation_dtype(device)
    started = time.perf_counter()
    embeds, _, _, embeds_info = clip_model.process_tokens([flat], device)
    position_ids, visual_masks, deepstack = qwen.build_image_inputs(embeds, embeds_info)
    length = embeds.shape[1]
    if position_ids is None:
        position_ids = torch.arange(length, device=device)[None]
        next_position = length
    else:
        next_position = int(position_ids.max()) + 1

    def freqs(ids):
        return precompute_freqs_cis(config.head_dim, ids, config.rope_theta, config.rope_scale, config.rope_dims,
                                    interleaved_mrope=getattr(config, "interleaved_mrope", False), device=device)

    def run(x, ids, caches, mask=None):
        rope = freqs(ids)
        out = []
        for i, layer in enumerate(llama.layers):
            x, cache = layer(x=x, attention_mask=mask, freqs_cis=rope, optimized_attention=attention_function,
                             past_key_value=caches[i])
            out.append(cache)
            if deepstack is not None and visual_masks is not None and i < len(deepstack) and x.shape[1] == length:
                x[visual_masks] = x[visual_masks] + deepstack[i].to(x)
        x = llama.norm(x[:, -1:]) if llama.norm is not None else x[:, -1:]
        return llama.lm_head(x)[0, -1], out

    x = embeds.to(dtype)
    mask = torch.empty(length, length, dtype=x.dtype, device=device).fill_(torch.finfo(x.dtype).min / 4).triu_(1)
    logits, caches = run(x, position_ids, [()] * len(llama.layers), mask)
    # grow the caches in place from here on (Attention writes into a preallocated cache when it has room)
    room = length + max_tokens
    caches = [_preallocate(cache, room) for cache in caches]

    generator = torch.Generator().manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    out_tokens = []
    for _ in range(max_tokens):
        token = _sample(logits, temperature, generator)
        if token in (IM_END, END_OF_TEXT):
            break
        out_tokens.append(token)
        x = llama.embed_tokens(torch.tensor([[token]], device=device)).to(dtype)
        ids = torch.full((3 if position_ids.shape[0] == 3 else 1, 1), next_position, device=device)
        next_position += 1
        logits, caches = run(x, ids, caches)
    elapsed = time.perf_counter() - started
    print(f"[Ideogram] Magic Prompt: {len(out_tokens)} tokens in {elapsed:.1f}s ({str(dtype).split('.')[-1]})")
    return tokenizer.tokenizer.decode(out_tokens, skip_special_tokens=True)


def generation_dtype(device) -> torch.dtype:
    """bf16 where the GPU has it: Forge runs the text encoder in float32, which is right for its one pass but casts
    every weight to float32 again for each generated token. Qwen3-VL is a bf16 model; float32 elsewhere (RTX 20)."""
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float32


def _preallocate(cache, room: int):
    key, value, index = cache
    if key.shape[2] >= room:
        return cache
    k = key.new_zeros(*key.shape[:2], room, key.shape[3])
    v = value.new_zeros(*value.shape[:2], room, value.shape[3])
    k[:, :, :index], v[:, :, :index] = key[:, :, :index], value[:, :, :index]
    return k, v, index


# --- the two tasks


def loaded_engine():
    """The Ideogram engine Magic Prompt runs on, or None. Forge loads the selected checkpoint at the first generation;
    when that checkpoint is Ideogram's and not loaded yet (just after a start or a switch), load it here. Call under
    Forge's queue_lock."""
    from modules import sd_models, shared

    from . import detect

    info = sd_models.model_data.forge_loading_parameters.get("checkpoint_info")
    if info is not None and detect.kind_of_file(info.filename) is not None:
        sd_models.forge_model_reload()
    engine = getattr(shared, "sd_model", None)
    return engine if getattr(engine, "is_ideogram", False) else None


class _EmbeddingInRam(torch.nn.Module):
    """Stands in for the text encoder's embed_tokens while Magic Prompt writes. Forge puts a model's biggest modules on
    the GPU first, and that table (1.19 GB in bf16) is the biggest, yet writing reads one row of it per token. This
    module has no parameters, so Forge leaves the table in RAM and gives its room to the layers, which work on every
    token; the rows are looked up there and sent to the GPU."""

    def __init__(self, real, device):
        super().__init__()
        object.__setattr__(self, "real", real)  # not a submodule: Forge must not see it
        self.compute_device = device

    def forward(self, ids):
        weight = self.real.weight
        return torch.nn.functional.embedding(ids.to(weight.device), weight).to(ids.device)


def _unload(patcher):
    """The text encoder off the GPU, all of it (Forge's unload_model forgets a model without moving it)."""
    from backend import memory_management

    for i, loaded in enumerate(memory_management.current_loaded_models):
        if loaded.model is patcher:
            loaded.model_unload()
            memory_management.current_loaded_models.pop(i)
            memory_management.soft_empty_cache()
            return


@contextlib.contextmanager
def writing(engine, pictures: bool):
    """The text encoder on the GPU as lean as writing allows, with the Magic Prompt LoRA on it, for a with block.

    Forge loads what fits of a model, biggest modules first, and keeps the rest in RAM, bringing it over for every
    token: on a 12 GB card that is most of the time a caption takes. The embedding table (1.19 GB) and, without
    pictures, the vision tower (0.59 GB) are left in RAM, so that room holds language layers instead: the text encoder
    is unloaded, loaded again without them, and unloaded at the end with them put back (the next generation loads it
    as usual). The LoRA leaves the GPU at the end too."""
    from backend import memory_management

    patcher = engine.forge_objects.clip.patcher
    text_engine = engine.text_engine_ideogram
    qwen = text_engine.text_encoder.transformer
    llama = qwen.model
    embedding, visual = llama.embed_tokens, getattr(qwen, "visual", None)
    weight = getattr(embedding, "weight", None)
    # a LoRA Forge merges into the table or the vision tower (from the prompt) needs them where Forge put them, and a
    # quantized table needs Forge's own lookup
    lean = (not any(".embed_tokens." in key or ".visual." in key for key in getattr(patcher, "patches", {}))
            and isinstance(weight, torch.Tensor) and "Quantized" not in type(weight).__name__
            and weight.dtype in (torch.bfloat16, torch.float16, torch.float32))
    try:
        if lean:
            _unload(patcher)
            llama.embed_tokens = _EmbeddingInRam(embedding, patcher.load_device)
            if visual is not None and not pictures:
                qwen.visual = torch.nn.Module()
        memory_management.load_model_gpu(patcher)
        with lora().applied(qwen, release=True) as applied:
            if len(applied.handles) < MIN_LANGUAGE_LAYERS:
                # the LoRA's layers are Qwen3-VL's, and this text encoder has few of them: not Ideogram's Qwen3-VL 8B
                print(f"[Ideogram] Magic Prompt: the text encoder has only {len(applied.handles)} of the LoRA's "
                      "layers; is it Ideogram's Qwen3-VL 8B (qwen3vl_8b_...)?")
            yield text_engine
    finally:
        if lean:
            _unload(patcher)
            llama.embed_tokens = embedding
            if visual is not None:
                qwen.visual = visual


def _ask(text_engine, system, user, images=(), seed=0):
    reply = generate(text_engine.text_encoder, text_engine.tokenizer, chat(system, user, len(images)), images,
                     settings.magic_max_tokens(), settings.magic_temperature(), seed)
    data = first_json(reply)
    if data is None:
        raise ValueError(f"Magic Prompt wrote no JSON (try another seed): {reply[:300]}")
    return data


def text_to_image(engine, prompt: str, width: int | None = None, height: int | None = None, seed: int = 0) -> str:
    """A JSON caption for a plain prompt; width and height give the aspect ratio (else the model picks)."""
    ratio = "auto" if not width or not height else aspect_ratio(width, height)
    with writing(engine, pictures=False) as text_engine:
        brief = _ask(text_engine, T2I_BRIEF, f"Aspect ratio: {ratio}\nPrompt: {prompt}", seed=seed)
        brief = brief.get("prompt", json.dumps(brief, ensure_ascii=False)) if isinstance(brief, dict) else str(brief)
        data = _ask(text_engine, T2I_CAPTION, f"Aspect ratio: {ratio}\nPrompt: {brief}", seed=seed)
    data.pop("aspect_ratio", None)
    composition = data.get("compositional_deconstruction", {})
    if isinstance(composition.get("elements"), list):
        composition["elements"] = [{k: v for k, v in e.items() if k != "bbox"} for e in composition["elements"]
                                   if isinstance(e, dict)]
    return caption.dumps(caption.normalize(data))


def edit(engine, prompt: str, pictures, seed: int = 0) -> str:
    """An instruction caption for an edit of pictures[0] (PIL), the others references."""
    ratios = "\n".join(f"  image {i}: {aspect_ratio(*p.size)}" for i, p in enumerate(pictures, start=1))
    with writing(engine, pictures=True) as text_engine:
        data = _ask(text_engine, EDIT, f"REFERENCE IMAGE ASPECT RATIOS:\n{ratios}\n\nUSER PROMPT:\n{prompt}",
                    [training_reference(p) for p in pictures], seed)
    instruction = data.get("instruction_caption", data)
    out = {"instruction_caption": {k: ([{e: entry[e] for e in ("type", "desc") if e in entry}
                                        for entry in instruction[k] if isinstance(entry, dict)]
                                       if isinstance(instruction[k], list) else instruction[k])
                                   for k in caption.INSTRUCTION if k in instruction}}
    return caption.dumps(caption.normalize(out))
