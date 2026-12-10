# Ideogram for Forge Neo
# A second Ideogram DiT built the way Forge builds the checkpoint's (dtype, INT8 ConvRot, fp8, device), for Ideogram
# 4's unconditional model, wrapped in a ModelPatcher so Forge's memory management loads it with the main model during
# sampling (UnetPatcher.extra_model_patchers_during_sampling) and offloads it afterwards.

import copy
import os

from . import detect
from .model import CONFIG_DIR, TRANSFORMER_CLASS


def load_dit_patcher(path: str, engine=None):
    from backend import loader, utils
    from backend.patcher.base import ModelPatcher

    if not str(path).lower().endswith((".safetensors", ".sft", ".gguf")):
        raise ValueError("the unconditional model must be a .safetensors or .gguf file")
    state_dict = utils.load_torch_file(path)
    prefix = detect.prefix_of(state_dict)
    if prefix is None:
        raise ValueError(f"{os.path.basename(path)} is not an Ideogram DiT")
    if prefix:
        state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    config = detect.detect(state_dict)
    if config["ref_in_channels"]:
        raise ValueError(f"{os.path.basename(path)} is an Ideogram 4.6 model, not Ideogram 4's unconditional one")

    from .model import Ideogram

    guess = copy.copy(getattr(engine, "model_config", None)) if engine is not None else None
    if not isinstance(guess, Ideogram):
        guess = Ideogram(config)
    guess.unet_config = dict(config)
    dit = loader.load_huggingface_component(guess, "transformer", "diffusers", TRANSFORMER_CLASS, CONFIG_DIR,
                                            state_dict)
    if dit is None:
        raise ValueError(f"{os.path.basename(path)} could not be built")
    return ModelPatcher(dit, load_device=dit.load_device, offload_device=dit.offload_device)
