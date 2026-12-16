# Ideogram for Forge Neo
# Runtime hooks into Forge Neo's loader and sampler. Every hook hands anything that is not Ideogram to the original
# function untouched; no Forge Neo file is changed.

import functools
import logging

import torch
from backend import loader
from backend.nn import krea
from huggingface_guess import detection, model_list

from .. import __version__
from . import detect, model
from .checkpoints import check_text_encoder, check_vae, to_native_layout
from .engine import IdeogramEngine
from .text_engine import TEXT_DIM
from .transformer import IdeogramDiT

logger = logging.getLogger("forge_ideogram")
_applied = [False]


def _hook_detection() -> None:
    original = detection.detect_unet_config

    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        config = detect.detect(state_dict, key_prefix)
        if config is not None:
            return config
        return original(state_dict, key_prefix, *args, **kwargs)

    detection.detect_unet_config = detect_unet_config


def _hook_components() -> None:
    original = loader.load_huggingface_component

    # functools.wraps keeps __wrapped__, which inspect.getsource follows: other extensions' compat checks that read the
    # loader's source still find Forge's branches through this hook
    @functools.wraps(original)
    def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
        if not isinstance(guess, model.Ideogram):
            return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)
        if cls_name == model.TRANSFORMER_CLASS:
            if isinstance(state_dict, dict):
                guess.unet_config.update(to_native_layout(state_dict))
            # the Krea 2 branch is Forge's generic DiT build (dtype, INT8 ConvRot, fp8, GGUF, device); it imports
            # backend.nn.krea.SingleStreamDiT inside the function, so the swap routes the build here
            original_dit = krea.SingleStreamDiT
            krea.SingleStreamDiT = IdeogramDiT
            try:
                return original(guess, component_name, lib_name, "Krea2Transformer2DModel", repo_path, state_dict)
            finally:
                krea.SingleStreamDiT = original_dit
        if cls_name == "Qwen3VLForConditionalGeneration":
            check_text_encoder(state_dict)
        elif cls_name == "AutoencoderKLFlux2":
            check_vae(state_dict)
        return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

    loader.load_huggingface_component = load_huggingface_component


def _hook_cond_concat() -> None:
    # Forge batches prompts of different lengths by repeating the shorter one; the DiT reads every text token at its own
    # position, so a repeated prompt is another prompt. Conditionings of different lengths run apart instead (ComfyUI
    # does the same). Only Ideogram's conditionings are 53248 wide.
    from backend.sampling.condition import ConditionCrossAttn

    original = ConditionCrossAttn.can_concat

    def can_concat(self, other):
        a, b = self.cond.shape, other.cond.shape
        if a[-1] == TEXT_DIM and a != b:
            return False
        return original(self, other)

    ConditionCrossAttn.can_concat = can_concat


def _hook_references() -> None:
    # ImageStitch runs only for the models dynamic_args.can_reference names, by loader flags; Ideogram has none
    from backend.args import dynamic_args

    original = dynamic_args.can_reference

    def can_reference(cls) -> bool:
        if original():
            return True
        from modules import shared

        return bool(getattr(shared.sd_model, "ideogram_references", False))

    dynamic_args.can_reference = classmethod(can_reference)


def _hook_sigmas() -> None:
    # Ideogram 4's polish steps need the schedule being sampled (guidance.py)
    from modules import sd_samplers_kdiffusion

    from . import guidance

    sampler = sd_samplers_kdiffusion.KDiffusionSampler
    original = sampler.get_sigmas
    if getattr(original, "_ideogram", False):
        return

    def get_sigmas(self, p, steps):
        sigmas = original(self, p, steps)
        if getattr(getattr(p, "sd_model", None), "is_ideogram", False):
            guidance.record_sigmas(sigmas)
        return sigmas

    get_sigmas._ideogram = True
    sampler.get_sigmas = get_sigmas


def _hook_prompt_comments() -> None:
    # a caption cut at its "#" colors by Forge's prompt comments or sd-dynamic-prompts: the prompt as written instead
    # (caption.recover_from_comments), before Forge encodes the prompts, only while an Ideogram checkpoint is loaded
    from modules import processing

    from .caption import recover_from_comments

    def wrap(cls, name, attribute, source):
        original = getattr(cls, name, None)
        if original is None or getattr(original, "_ideogram_comments", False):
            return

        @functools.wraps(original)
        def method(self, *args, **kwargs):
            prompts = getattr(self, attribute, None)
            written = getattr(self, source, None)
            if getattr(getattr(self, "sd_model", None), "is_ideogram", False) and isinstance(prompts, list) and prompts:
                sources = written if isinstance(written, list) else [written] * len(prompts)
                fixed = [recover_from_comments(sources[min(i, len(sources) - 1)], text)
                         for i, text in enumerate(prompts)]
                if fixed != prompts:
                    setattr(self, attribute, fixed)
                    print("[Ideogram] JSON caption taken as written: its # colors had been cut as prompt comments")
            return original(self, *args, **kwargs)

        method._ideogram_comments = True
        setattr(cls, name, method)

    wrap(processing.StableDiffusionProcessing, "setup_conds", "prompts", "prompt")
    wrap(processing.StableDiffusionProcessingTxt2Img, "calculate_hr_conds", "hr_prompts", "hr_prompt")


def _hook_unload() -> None:
    # the Ideogram engine stays alive until Forge's unload of all models has run (engine.ALIVE), then goes
    from backend import memory_management

    from . import engine

    original = memory_management.unload_all_models
    if getattr(original, "_ideogram", False):
        return

    @functools.wraps(original)
    def unload_all_models(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            from modules import sd_models

            current = getattr(getattr(sd_models, "model_data", None), "sd_model", None)
            engine.ALIVE[:] = [e for e in engine.ALIVE if e is current]

    unload_all_models._ideogram = True
    memory_management.unload_all_models = unload_all_models


def _optional(what: str, register) -> None:
    try:
        register()
    except Exception as e:  # noqa: BLE001 - the model still works without it
        logger.warning(f"[Ideogram] could not add {what}: {e}")


def _hook_pass_size() -> None:
    from modules import processing

    from . import pass_size

    pass_size.hook(processing)


def apply() -> None:
    if _applied[0]:
        return
    _hook_detection()
    if model.Ideogram not in model_list.models:
        model_list.models.append(model.Ideogram)
    if IdeogramEngine not in loader.possible_models:
        loader.possible_models = (*loader.possible_models, IdeogramEngine)
    _hook_components()
    _hook_cond_concat()
    _hook_pass_size()

    from . import lora, presets, schedule, settings

    _optional("ImageStitch's reference pictures", _hook_references)
    _optional("the polish steps", _hook_sigmas)
    _optional("JSON captions kept whole through prompt comments", _hook_prompt_comments)
    _optional("a clean unload at a checkpoint change", _hook_unload)
    _optional("its settings", settings.register)
    _optional("the Ideogram schedule types", schedule.register)
    _optional("the ideogram UI preset", presets.register)
    lora.install()
    _applied[0] = True
    print(f"[Ideogram] native backend {__version__} enabled (Ideogram 4 and 4.6; torch {torch.__version__})")
