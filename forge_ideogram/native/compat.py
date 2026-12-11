# Ideogram for Forge Neo
# Checks, before anything is patched, that this Forge Neo has every piece the backend builds on, and that no other
# Ideogram backend (Forge Neo's own one day, or another extension) is already registered.

import importlib
import inspect

# The UI preset is not here: presets.py adapts to either preset system of Forge Neo, and without one the model still
# works
REQUIRED = {
    "backend.args": ("dynamic_args",),
    "backend.attention": ("attention_function",),
    "backend.memory_management": ("load_model_gpu", "cast_to"),
    "backend.misc.image_resize": ("resize_reference",),
    "backend.loader": ("load_huggingface_component", "possible_models"),
    "backend.nn.krea": ("SingleStreamDiT",),
    "backend.nn.llm.llama": ("Qwen3VL",),
    "backend.nn.vae": ("AutoencoderKLFlux2", "DiagonalGaussianDistribution"),
    "backend.diffusion_engine.base": ("ForgeDiffusionEngine", "ForgeObjects"),
    "backend.patcher.base": ("ModelPatcher",),
    "backend.patcher.clip": ("CLIP",),
    "backend.patcher.lora": ("model_lora_keys_unet",),
    "backend.patcher.unet": ("UnetPatcher",),
    "backend.patcher.vae": ("VAE",),
    "backend.sampling.condition": ("ConditionCrossAttn",),
    "backend.text_processing._comfy": ("SDClipModel", "SDTokenizer", "INF"),
    "backend.text_processing.emphasis": ("EmphasisNone", "uses_emphasis"),
    "backend.utils": ("load_torch_file",),
    "modules.sd_schedulers": ("Scheduler", "all_schedulers", "schedulers", "schedulers_map"),
    "modules.sd_samplers_kdiffusion": ("KDiffusionSampler",),
    "huggingface_guess.detection": ("detect_unet_config",),
    "huggingface_guess.model_list": ("models", "BASE", "ModelType"),
    "huggingface_guess.latent": ("Flux2",),
}

# the DiT goes through the Krea 2 branch of the loader (Forge's generic DiT build), the autoencoder and the Qwen3-VL 8B
# text encoder through theirs
LOADER_BRANCHES = ("Krea2Transformer2DModel", "AutoencoderKLFlux2", "Qwen3VLForConditionalGeneration")
# image_model values other Ideogram backends register
OTHER_BACKENDS = ("ideogram4", "ideogram", "ideogram46")


def other_backend() -> str | None:
    """The name of an Ideogram model already registered by someone else, when there is one."""
    from huggingface_guess import model_list

    from .model import Ideogram

    for config in model_list.models:
        if config is Ideogram:
            continue
        if getattr(config, "unet_config", {}).get("image_model") in OTHER_BACKENDS:
            return f"{getattr(config, '__module__', '?')}.{getattr(config, '__name__', config)}"
    return None


def check() -> list[str]:
    problems = []
    for name, attributes in REQUIRED.items():
        try:
            module = importlib.import_module(name)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [a for a in attributes if not hasattr(module, a)]
        if missing:
            problems.append(f"{name} is missing {', '.join(missing)}")
    if problems:
        return problems

    from backend import loader
    from backend.args import dynamic_args
    from backend.patcher.unet import UnetPatcher
    from huggingface_guess.model_list import ModelType

    if not hasattr(ModelType, "FLOW"):
        problems.append("huggingface_guess has no FLOW model type")
    missing = [n for n in ("can_reference", "is_referencing", "ref_latents") if not hasattr(dynamic_args, n)]
    if missing:
        problems.append(f"backend.args.dynamic_args is missing {', '.join(missing)}")
    if not hasattr(UnetPatcher, "add_extra_model_patcher_during_sampling"):
        problems.append("the UnetPatcher has no extra model patchers during sampling")
    # the whole module: another extension may have wrapped load_huggingface_component already
    source = inspect.getsource(loader)
    missing = [b for b in LOADER_BRANCHES if f'"{b}"' not in source]
    if missing:
        problems.append(f"the model loader has no {', '.join(missing)} branch")
    if "qwen3vl_8b" not in source:
        problems.append("the model loader does not know the Qwen3-VL 8B text encoder")
    return problems


def report(problems: list[str]) -> None:
    print("[Ideogram] this Forge Neo is too old or too new for the extension, which stays disabled (Forge Neo itself "
          "works as usual):")
    for problem in problems:
        print(f"           {problem}")


def report_other(name: str) -> None:
    print(f"[Ideogram] another Ideogram backend is already installed ({name}): this extension stays disabled so the "
          "two do not fight over the same checkpoints. Disable one of them in Extensions.")
