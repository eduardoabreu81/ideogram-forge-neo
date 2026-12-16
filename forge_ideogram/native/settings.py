# Ideogram for Forge Neo
# The extension's options, on an "Ideogram" page under Settings -> Extensions. Every getter falls back to its default
# outside Forge (CPU tests) and before the options exist.

import os
import time

SECTION = ("ideogram", "Ideogram")
PAGE = "Settings -> Extensions -> Ideogram"

AUTOMATIC = "Automatic"
NONE = "None"

# option -> (default, label, info)
OPTIONS = {
    "ideogram_do_reference": (True, "[Ideogram 4.6] Enable Reference",
                              "the img2img picture and ImageStitch's are pictures to edit or combine ; off: img2img "
                              "is plain image-to-image"),
    "ideogram_edit_size": (True, "[Ideogram 4.6] Edit at the picture's own size",
                           "an img2img edit at Denoising strength 1 is made at the edited picture's size on the "
                           "32-pixel grid, then brought back to the picture's size, as Ideogram's pipeline does, "
                           "whatever Width and Height say"),
    "ideogram_references_own_size": (True, "[Ideogram 4.6] ImageStitch pictures at their own size",
                                     "each reference keeps its size on the 32-pixel grid (up to 4096x4096 pixels), "
                                     "as Ideogram's pipeline does ; off: Forge's Maximum Side Length for Reference "
                                     "Images"),
    "ideogram_guidance": (True, "[Ideogram 4] Ideogram's guidance",
                          "the negative pass runs on the picture alone with unconditional weights, as Ideogram 4's "
                          "pipeline does ; needs an unconditional model or LoRA below, otherwise the negative prompt "
                          "runs as usual"),
    "ideogram_unconditional": (AUTOMATIC, "[Ideogram 4] Unconditional weights",
                               "ideogram4_unconditional_*.safetensors (Comfy-Org/Ideogram-4) or *uncond*.gguf in a checkpoint folder, "
                               "or ostris' ideogram_4_unconditional_lora in the LoRA folder ; Automatic takes the "
                               "full model when there is one, else the LoRA"),
    "ideogram_unconditional_lora_strength": (1.0, "[Ideogram 4] Unconditional LoRA strength", ""),
    "ideogram_unconditional_loras": (True, "[Ideogram 4] The prompt's LoRAs in the unconditional model too",
                                     "with the full unconditional model, the prompt's LoRAs act in both passes of the "
                                     "guidance (in their boxes for regional ones); off, as diffusers runs it, the "
                                     "guidance multiplies a LoRA's effect about 7 times"),
    "ideogram_polish": (True, "[Ideogram 4] Polish steps",
                        "the last steps run at the polish guidance (Ideogram's presets: 7, then 3)"),
    "ideogram_polish_guidance": (3.0, "[Ideogram 4] Polish guidance", "used only when CFG is above it"),
    "ideogram_polish_steps": (-1, "[Ideogram 4] Polish step count",
                              "-1: as Ideogram's presets, ceil(steps / 16): 1 of 12, 2 of 20, 3 of 48"),
    "ideogram_46_settings": (True, "[Ideogram 4.6] Its own sampling settings",
                             "selecting an Ideogram 4.6 checkpoint sets Steps, CFG and Schedule type to 12, 1, "
                             "Ideogram 4.6 when they are still Ideogram 4's, and back ; other values are kept"),
    "ideogram_snapback": (True, "[Ideogram 4.6] Snapback",
                          "after an edit, the pixels it did not change come back from the edited picture ; off for "
                          "a restyle of the whole picture"),
    "ideogram_snapback_threshold": (15.0, "[Ideogram 4.6] Snapback change threshold", "0 to 255"),
    "ideogram_snapback_blur": (8.0, "[Ideogram 4.6] Snapback blur", "sigma of the difference before the threshold"),
    "ideogram_snapback_feather": (60.0, "[Ideogram 4.6] Snapback feather", "pixels of blend around a change"),
    "ideogram_snapback_shade": (True, "[Ideogram 4.6] Snapback shade match",
                                "shift the edit's colours to the original's just outside the changed areas"),
    "ideogram_regional_lora": (True, "[Ideogram] Regional LoRA",
                               "a &lt;lora:...&gt; tag inside an element of a JSON caption acts only inside that element's "
                               "box (and on its own words) ; a tag anywhere else stays global"),
    "ideogram_caption_check": (True, "[Ideogram] Check JSON captions",
                               "a JSON prompt is checked against Ideogram's caption schema and its keys put in the "
                               "trained order ; what is wrong is shown in the console"),
    "ideogram_magic_temperature": (0.7, "[Ideogram] Magic Prompt temperature", "0 is greedy decoding"),
    "ideogram_magic_max_tokens": (2048, "[Ideogram] Magic Prompt maximum length", "tokens"),
}

SLIDERS = {
    "ideogram_unconditional_lora_strength": {"minimum": 0.0, "maximum": 2.0, "step": 0.05},
    "ideogram_polish_guidance": {"minimum": 0.0, "maximum": 10.0, "step": 0.5},
    "ideogram_polish_steps": {"minimum": -1, "maximum": 10, "step": 1},
    "ideogram_snapback_threshold": {"minimum": 1, "maximum": 64, "step": 0.5},
    "ideogram_snapback_blur": {"minimum": 0, "maximum": 32, "step": 0.5},
    "ideogram_snapback_feather": {"minimum": 0, "maximum": 200, "step": 5},
    "ideogram_magic_temperature": {"minimum": 0.0, "maximum": 1.5, "step": 0.05},
    "ideogram_magic_max_tokens": {"minimum": 256, "maximum": 4096, "step": 64},
}


def _get(option: str):
    default = OPTIONS[option][0]
    try:
        from modules.shared import opts

        value = getattr(opts, option, default)
        return default if value is None else value
    except Exception:  # noqa: BLE001 - outside Forge, or before the options exist
        return default


def _number(option: str, low: float, high: float) -> float:
    try:
        return min(max(float(_get(option)), low), high)
    except (TypeError, ValueError):
        return float(OPTIONS[option][0])


def references_enabled() -> bool:
    return bool(_get("ideogram_do_reference"))


def edit_at_own_size() -> bool:
    return bool(_get("ideogram_edit_size"))


def references_at_own_size() -> bool:
    return bool(_get("ideogram_references_own_size"))


def ideogram_guidance_enabled() -> bool:
    return bool(_get("ideogram_guidance"))


def polish_enabled() -> bool:
    return bool(_get("ideogram_polish"))


def polish_guidance() -> float:
    return _number("ideogram_polish_guidance", 0.0, 30.0)


def polish_steps() -> int:
    return int(_number("ideogram_polish_steps", -1, 100))


def unconditional_lora_strength() -> float:
    return _number("ideogram_unconditional_lora_strength", 0.0, 4.0)


def own_settings_enabled() -> bool:
    return bool(_get("ideogram_46_settings"))


def snapback_enabled() -> bool:
    return bool(_get("ideogram_snapback"))


def snapback_threshold() -> float:
    return _number("ideogram_snapback_threshold", 0.0, 255.0)


def snapback_blur() -> float:
    return _number("ideogram_snapback_blur", 0.0, 64.0)


def snapback_feather() -> float:
    return _number("ideogram_snapback_feather", 0.0, 512.0)


def snapback_shade() -> bool:
    return bool(_get("ideogram_snapback_shade"))


def unconditional_loras_enabled() -> bool:
    return bool(_get("ideogram_unconditional_loras"))


def regional_lora_enabled() -> bool:
    return bool(_get("ideogram_regional_lora"))


def caption_check_enabled() -> bool:
    return bool(_get("ideogram_caption_check"))


def magic_temperature() -> float:
    return _number("ideogram_magic_temperature", 0.0, 2.0)


def magic_max_tokens() -> int:
    return int(_number("ideogram_magic_max_tokens", 64, 32768))


# --- the unconditional weights: files found in Forge's model folders


def forge_folders(name: str, single: str | None = None, many: str | None = None) -> list[str]:
    """A kind of model's folders in Forge: models/<name> (or the folder of the --<single> option), then the ones the
    --<many> option lists. --forge-ref-a1111-home, --forge-ref-comfy-home and extra_model_paths.yaml add their folders
    to --lora-dirs, --text-encoder-dirs and --ckpt-dirs. Empty outside Forge."""
    try:
        from modules import paths, shared
    except Exception:  # noqa: BLE001
        return []
    options = getattr(shared, "cmd_opts", None)
    folders = [(single and getattr(options, single, None)) or os.path.join(getattr(paths, "models_path", "models"), name)]
    extra = getattr(options, many, None) if many else None
    if isinstance(extra, (list, tuple)):
        folders += [str(f) for f in extra if f]
    return list(dict.fromkeys(str(f) for f in folders if f))


def _folders() -> list[tuple[str, str]]:
    """(kind hint, folder) for the checkpoint, diffusion-model and LoRA folders Forge uses."""
    folders = [("model", f) for f in forge_folders("Stable-diffusion", "ckpt_dir", "ckpt_dirs")]
    folders += [("model", f) for f in forge_folders("diffusion_models") + forge_folders("unet")]
    folders += [("lora", f) for f in forge_folders("Lora", "lora_dir", "lora_dirs")]
    seen, out = set(), []
    for kind, folder in folders:
        if folder and os.path.isdir(folder) and os.path.abspath(folder) not in seen:
            seen.add(os.path.abspath(folder))
            out.append((kind, folder))
    return out


_files_cache = {"time": 0.0, "files": []}
CACHE_SECONDS = 30.0


def unconditional_files() -> list[tuple[str, str]]:
    """(kind hint, path) of every .safetensors or .gguf whose name says unconditional, full models first. The folders are
    walked at most every CACHE_SECONDS: guidance asks at every step."""
    if time.monotonic() - _files_cache["time"] < CACHE_SECONDS:
        return list(_files_cache["files"])
    found = []
    for kind, folder in _folders():
        for root, _, files in os.walk(folder, followlinks=True):  # as Forge lists them
            for name in files:
                if name.lower().endswith((".safetensors", ".gguf")) and "uncond" in name.lower():
                    found.append((kind, os.path.join(root, name)))
    found.sort(key=lambda item: (item[0] != "model", item[1].lower()))
    _files_cache.update(time=time.monotonic(), files=found)
    return list(found)


def _choices() -> list[str]:
    return [AUTOMATIC, NONE, *[os.path.basename(path) for _, path in unconditional_files()]]


_forgotten: set = set()


def forget_unconditional(path: str) -> None:
    """A file that failed to load is not tried again in this session."""
    _forgotten.add(path)


def unconditional_path() -> str | None:
    choice = str(_get("ideogram_unconditional") or AUTOMATIC)
    if choice == NONE:
        return None
    files = [path for _, path in unconditional_files() if path not in _forgotten]
    if choice == AUTOMATIC:
        return files[0] if files else None
    return next((path for path in files if os.path.basename(path) == choice), None)


def register(names=None) -> None:
    """Adds the options, or only those named (reForge has fewer)."""
    import gradio as gr
    from modules import shared
    from modules.options import OptionInfo

    for option, (default, label, info) in OPTIONS.items():
        if option in shared.opts.data_labels or (names is not None and option not in names):
            continue
        if option == "ideogram_unconditional":
            entry = OptionInfo(default, label, gr.Dropdown, lambda: {"choices": _choices()}, section=SECTION)
        elif option in SLIDERS:
            entry = OptionInfo(default, label, gr.Slider, SLIDERS[option], section=SECTION)
        else:
            entry = OptionInfo(default, label, section=SECTION)
        if info:
            entry = entry.info(info)
        shared.opts.add_option(option, entry)
