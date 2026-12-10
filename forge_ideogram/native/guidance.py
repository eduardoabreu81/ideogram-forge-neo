# Ideogram for Forge Neo
# Ideogram 4's own classifier-free guidance, as its inference code runs it (pipeline_ideogram4.py, Apache-2.0):
#
#   v = w * v_cond + (1 - w) * v_uncond
#
# where v_cond is the model on the prompt and the picture, and v_uncond is a second, unconditional model on the picture's
# tokens alone (no text at all: an image-only sequence), and w follows a schedule: 7 for the main steps and 3 for the
# last "polish" steps (1 of 12, 2 of 20, 3 of 48 in its presets).
#
# In Forge the negative prompt's pass is the unconditional one. With "Ideogram guidance" on, that pass runs image-only
# with unconditional weights, whatever the negative prompt says:
#   - the unconditional model (ideogram4_unconditional_*.safetensors, Comfy-Org/Ideogram-4), loaded next to the main
#     one and kept in Forge's memory management for the whole sampling, or
#   - ostris' unconditional LoRA (ideogram_4_unconditional_lora_r16, 109 MB), the difference of the two models as a
#     LoRA, applied to the conditional model during that pass only: light, close to the full model.
# Without either, the negative prompt runs on the conditional model, as Forge does for every model.
#
# The polish steps are a conditioning modifier: Forge asks it for the guidance of every step, and it answers with the
# polish value for the last steps of the schedule being sampled (recorded by patches.py from Forge's get_sigmas).
#
# Ideogram 4.6 runs without guidance: none of this applies to it.

import math
import os
import threading

import torch

from . import lora_delta, settings

COND, UNCOND = 0, 1
POLISH_GUIDANCE = 3.0

# the sigmas of the schedule being sampled, per sampling pass (patches.py records them)
_schedule = {"sigmas": None}
_lock = threading.Lock()


# --- the schedule of the guidance


def record_sigmas(sigmas) -> None:
    try:
        _schedule["sigmas"] = [float(s) for s in sigmas]
    except (TypeError, ValueError):
        _schedule["sigmas"] = None


def polish_steps(steps: int) -> int:
    """How many of the last steps run at the polish guidance: Ideogram's presets have 1 of 12, 2 of 20 and 3 of 48,
    which is ceil(steps / 16); a setting may give the number instead."""
    fixed = settings.polish_steps()
    if fixed >= 0:
        return min(fixed, steps)
    return min(steps, math.ceil(steps / 16)) if steps > 0 else 0


def step_index(sigma: float, sigmas) -> int | None:
    """The index of the step whose start is sigma in a schedule of steps + 1 sigmas, or None."""
    if not sigmas or len(sigmas) < 2:
        return None
    best = min(range(len(sigmas) - 1), key=lambda i: abs(sigmas[i] - sigma))
    if abs(sigmas[best] - sigma) > 1e-4 * max(1.0, abs(sigma)):
        return None
    return best


def guidance_for(sigma: float, cond_scale: float, sigmas=None) -> float:
    """The guidance of the step at sigma: cond_scale, or the polish value for the last steps."""
    sigmas = _schedule["sigmas"] if sigmas is None else sigmas
    polish = settings.polish_guidance()
    if cond_scale <= polish or polish <= 0:
        return cond_scale
    index = step_index(sigma, sigmas)
    if index is None:
        return cond_scale
    steps = len(sigmas) - 1
    return polish if index >= steps - polish_steps(steps) else cond_scale


def _is_ideogram4(model) -> bool:
    from .transformer import IdeogramDiT

    dit = getattr(model, "diffusion_model", None)
    return isinstance(dit, IdeogramDiT) and not dit.has_references


def conditioning_modifier(model, x, timestep, uncond, cond, cond_scale, model_options, seed):
    """Forge's per-step hook (model_options["conditioning_modifiers"]): the polish guidance of Ideogram 4."""
    if _is_ideogram4(model) and settings.polish_enabled() and cond_scale > 1.0:
        sigma = float(timestep.flatten()[0]) if torch.is_tensor(timestep) else float(timestep)
        cond_scale = guidance_for(sigma, cond_scale)
    return model, x, timestep, uncond, cond, cond_scale, model_options, seed


# --- the unconditional pass


LoraDelta = lora_delta.LoraDelta


class Unconditional:
    """The unconditional weights in use: a full model or a LoRA, loaded once per file."""

    def __init__(self):
        self.path = None
        self.kind = None  # "model" or "lora"
        self.lora = None
        self.patcher = None  # Forge's ModelPatcher of the unconditional DiT

    def clear(self):
        if self.patcher is not None:
            release_from_forge(self.patcher)
        self.path, self.kind, self.lora, self.patcher = None, None, None, None

    @property
    def dit(self):
        return None if self.patcher is None else self.patcher.model


def release_from_forge(patcher) -> None:
    """Unload a ModelPatcher this module drops from Forge's loaded models first: Forge keeps only a weak reference to
    it, and an entry whose model was collected breaks Forge's next unload (at the next checkpoint change)."""
    try:
        from backend import memory_management as mm
    except Exception:  # noqa: BLE001 - CPU tests
        return
    for i in reversed(range(len(mm.current_loaded_models))):
        loaded = mm.current_loaded_models[i]
        if loaded.model is patcher:
            try:
                loaded.model_unload()
            except Exception:  # noqa: BLE001 - it goes from the list either way
                pass
            mm.current_loaded_models.pop(i)
    mm.cleanup_models()
    mm.soft_empty_cache()


_unconditional = Unconditional()


def classify(path: str) -> str | None:
    """"lora" for a LoRA file (lora_A / lora_B keys), "model" for an Ideogram 4 DiT, None otherwise; from the
    safetensors header only."""
    from . import detect

    header = detect.read_header(path)
    if not header:
        return None
    if any(k.endswith((".lora_A.weight", ".lora_down.weight")) for k in header):
        return "lora"
    if detect.kind_of_header(header) == detect.IDEOGRAM_4:
        return "model"
    return None


def load(path: str, engine=None) -> Unconditional:
    """The unconditional weights of path, loaded on first use (and again when the file changes)."""
    with _lock:
        if _unconditional.path == path and _unconditional.kind is not None:
            return _unconditional
        _unconditional.clear()
        kind = classify(path)
        if kind == "lora":
            from safetensors.torch import load_file

            _unconditional.lora = LoraDelta(load_file(path), settings.unconditional_lora_strength())
            print(f"[Ideogram] unconditional LoRA {os.path.basename(path)}: {len(_unconditional.lora)} layers")
        elif kind == "model":
            from . import loading

            _unconditional.patcher = loading.load_dit_patcher(path, engine)
            print(f"[Ideogram] unconditional model {os.path.basename(path)} loaded")
        else:
            raise ValueError(f"{os.path.basename(path)} is neither an Ideogram 4 unconditional model nor a LoRA")
        _unconditional.path, _unconditional.kind = path, kind
        return _unconditional


def current():
    """The unconditional weights for this generation, or None (guidance off, no file chosen, or not Ideogram 4)."""
    if not settings.ideogram_guidance_enabled():
        return None
    path = settings.unconditional_path()
    if not path:
        return None
    try:
        from modules import shared

        engine = shared.sd_model
    except Exception:  # noqa: BLE001 - CPU tests
        engine = None
    try:
        return load(path, engine)
    except Exception as e:  # noqa: BLE001 - the generation goes on with the negative prompt
        print(f"[Ideogram] the unconditional weights could not be used, the negative prompt runs instead: {e}")
        settings.forget_unconditional(path)
        return None


def unconditional_pass(dit, x, timestep, transformer_options, weights: Unconditional):
    if weights.kind == "model":
        other = weights.dit
        return other.compute(x, timestep, None, transformer_options, image_only=True)
    with weights.lora.applied(dit):
        return dit.compute(x, timestep, None, transformer_options, image_only=True)


def route(dit, x, timestep, context, transformer_options, ref_latents=None):
    """The velocity of a batch whose unconditional rows take Ideogram 4's image-only pass, or None to let the DiT run
    the batch as it is (not Ideogram 4, guidance off, or no unconditional row)."""
    chunks = (transformer_options or {}).get("cond_or_uncond")
    if dit.has_references or not chunks or UNCOND not in chunks:
        return None
    weights = current()
    if weights is None:
        return None
    rows = x.shape[0] // len(chunks)
    out = torch.empty_like(x)
    cond = [i for i, kind in enumerate(chunks) if kind != UNCOND]
    uncond = [i for i, kind in enumerate(chunks) if kind == UNCOND]

    def take(tensor, indices):
        return torch.cat([tensor[i * rows:(i + 1) * rows] for i in indices])

    def put(result, indices):
        for n, i in enumerate(indices):
            out[i * rows:(i + 1) * rows] = result[n * rows:(n + 1) * rows].to(out.dtype)

    def options(kind, count):
        # each part's own cond / uncond rows, for whatever reads them (regional LoRA)
        return {**(transformer_options or {}), "cond_or_uncond": [kind] * count}

    if cond:
        put(dit.compute(take(x, cond), take(timestep, cond), take(context, cond), options(COND, len(cond)),
                        ref_latents), cond)
    put(unconditional_pass(dit, take(x, uncond), take(timestep, uncond), options(UNCOND, len(uncond)), weights),
        uncond)
    return out


def extra_patchers():
    """The ModelPatchers Forge should load with the model for this sampling (the full unconditional model)."""
    weights = current()
    if weights is not None and weights.kind == "model" and weights.patcher is not None:
        return [weights.patcher]
    return []
