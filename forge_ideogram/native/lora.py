# Ideogram for Forge Neo
# Ideogram LoRAs on Forge's own LoRA path. The DiT keeps Ideogram's module names, so Forge's generic map already finds
# "diffusion_model.<layer>" and "lora_unet_<layer>"; this adds the "transformer." prefix and bare names other trainers
# write (ai-toolkit, diffusers), and the diffusers layout: attention.to_q / to_k / to_v go to their third of a stacked
# qkv, attention.to_out.0 to "o".
#
# The hook wraps model_lora_keys_unet where backend.patcher.lora and Forge's LoRA extension (networks) hold it, and
# adds keys only for an Ideogram DiT; every other model gets Forge's map untouched.

import sys

STACKED = {"attention.qkv": ("attention.to_q", "attention.to_k", "attention.to_v")}
RENAMED = {"attention.o": "attention.to_out.0"}
_hooked = [False]


def lora_keys(model_state_dict) -> dict:
    """LoRA key -> model key, or (model key, (dim, offset, size)) for a part of a stacked weight."""
    key_map = {}
    for key in model_state_dict:
        if not key.startswith("diffusion_model.") or not key.endswith(".weight"):
            continue
        layer = key[len("diffusion_model."):-len(".weight")]
        targets = [(layer, key)]
        for suffix, other in RENAMED.items():
            if layer.endswith(f".{suffix}"):
                targets.append((layer[: -len(suffix)] + other, key))
        for suffix, parts in STACKED.items():
            if layer.endswith(f".{suffix}"):
                size = model_state_dict[key].shape[0] // len(parts)
                base = layer[: -len(suffix)]
                targets += [(base + name, (key, (0, i * size, size))) for i, name in enumerate(parts)]
        for name, to in targets:
            for alias in (f"diffusion_model.{name}", f"transformer.{name}", name, f"lora_unet_{name.replace('.', '_')}",
                          f"lycoris_{name.replace('.', '_')}"):
                key_map.setdefault(alias, to)
    return key_map


def _is_ideogram(model) -> bool:
    from .transformer import IdeogramDiT

    return isinstance(getattr(model, "diffusion_model", None), IdeogramDiT)


def _wrap(original, is_ideogram=_is_ideogram):
    if getattr(original, "_ideogram", False):
        return original

    def model_lora_keys_unet(model, key_map=None):
        key_map = original(model, {} if key_map is None else key_map)
        if is_ideogram(model):
            for alias, to in lora_keys(model.state_dict()).items():
                key_map.setdefault(alias, to)
        return key_map

    model_lora_keys_unet._ideogram = True
    return model_lora_keys_unet


def install() -> bool:
    from backend.patcher import lora as forge_lora

    forge_lora.model_lora_keys_unet = _wrap(forge_lora.model_lora_keys_unet)
    networks = sys.modules.get("networks")
    if networks is None or not hasattr(networks, "model_lora_keys_unet"):
        return False
    networks.model_lora_keys_unet = _wrap(networks.model_lora_keys_unet)
    _hooked[0] = True
    return True


def ensure_installed() -> None:
    if not _hooked[0]:
        install()
