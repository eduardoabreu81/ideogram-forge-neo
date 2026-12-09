# Ideogram for Forge Neo
# The huggingface_guess entry that makes Forge's loader recognize an Ideogram checkpoint.

import os

import torch
from huggingface_guess import latent
from huggingface_guess.model_list import BASE, ModelType

from . import detect

# absolute: the loader joins it with its own huggingface folder, and os.path.join keeps an absolute second part. The
# engine clears the loader's flags, which it sets from substrings of this path ("klein", "edit", "wan", ...)
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "huggingface", "ideogram4")
TEXT_ENCODER = "qwen3vl_8b"
TRANSFORMER_CLASS = "IdeogramTransformer2DModel"


class Ideogram(BASE):
    huggingface_repo = CONFIG_DIR
    unet_config = {"image_model": detect.IMAGE_MODEL}
    unet_extra_config = {}

    # rectified flow on a linear time grid: sigma is the model's 1 - t (the DiT flips it); the shift is set per sampling
    # pass from the picture's size (schedule.py)
    sampling_settings = {"shift": 1.0, "multiplier": 1.0}
    memory_usage_factor = 11.6
    # float16 too: the DiT keeps its residual in float32 and scales its branches there (transformer.py)
    supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]
    latent_format = latent.Flux2

    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]
    unet_target = "transformer"

    def clip_target(self, state_dict={}):
        return {f"{TEXT_ENCODER}.transformer": "text_encoder"}

    def model_type(self, state_dict):
        return ModelType.FLOW
