# Ideogram support — reForge (Panchovix)
# reForge loads and samples Ideogram 4 and 4.6 itself, on ComfyUI's code (comfy/ldm/ideogram4). Ideogram 4.6 is whole
# there: its schedule, reference pictures, snapback and Magic Prompt are recipes reForge turns on by itself. Ideogram 4
# runs as any other model: the negative prompt as the unconditional pass, a flow schedule with no size rule, and the
# FLUX.2 autoencoder's own latent statistics. This module adds what its pipeline does (the same parts as on Forge Neo):
#   - Ideogram's guidance: the unconditional pass on the picture alone, with the unconditional model loaded next to the
#     main one, or with ostris' unconditional LoRA on it; and the polish steps (native/guidance.py);
#   - the Ideogram schedule types, at the size of each pass, and the same size rule for every other type
#     (native/schedule.py);
#   - Ideogram's latent statistics for Ideogram 4 (ComfyUI has them for 4.6 only);
#   - JSON captions in the trained form, whole again when their "#" colors were cut as prompt comments, which reForge
#     always does (native/caption.py);
#   - LoRAs per box (native/regional_lora.py), and the prompt's LoRAs in the unconditional model too;
#   - the starting noise of an Ideogram 4.6 edit shuffled, so that the seed that made a picture can edit it
#     (native/edit_noise.py);
#   - reForge's own Magic Prompt enhancer for Ideogram 4, whose captions have the same format.
# All in memory, before any model loads; no reForge file is edited.

import functools
import os
import re

from .native import caption, edit_noise, guidance, lora, lora_delta, regional_lora, schedule, settings

TAG = "[Ideogram]"
SCRIPT_TITLE = "Ideogram"  # the title of the extension's script, as reForge lists it
FOUR, FOUR_SIX = "Ideogram4", "Ideogram46"  # reForge's family names: ComfyUI's model classes
MAGIC_PROMPT = "ideogram46_magic_prompt"  # reForge's recipe
DEFAULTS = {"steps": schedule.DEFAULT[5], "cfg": schedule.DEFAULT[6], "sampler": "euler", "scheduler": schedule.DEFAULT[0]}
OPTIONS = ("ideogram_guidance", "ideogram_unconditional", "ideogram_unconditional_lora_strength",
           "ideogram_unconditional_loras", "ideogram_polish", "ideogram_polish_guidance", "ideogram_polish_steps",
           "ideogram_regional_lora", "ideogram_caption_check")
INFOTEXT = "Ideogram unconditional"

# the running batch's prompts as written, <lora:...> tags included (first pass and hires), for the LoRAs per box
# the key of an edit's reference pictures while it samples
_generation = {"tagged": [], "edit_key": 0}
_lora = {"key": None, "delta": None}


def available() -> bool:
    """True on reForge: its family hints and ComfyUI's Ideogram 4 import."""
    try:
        import comfy.ldm.ideogram4.model  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
        import modules_forge.native_pipeline  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def check() -> list[str]:
    problems = []
    try:
        import comfy.latent_formats
        import comfy.samplers
        import comfy.supported_models
        from modules import sd_schedulers
        from modules_forge import family_hints, native_pipeline, role_loader

        for name in (FOUR, FOUR_SIX):
            if name not in (getattr(family_hints, "HINTS", None) or {}) or not hasattr(comfy.supported_models, name):
                problems.append(f"reForge has no {name} family")
        for owner, names in ((native_pipeline, ("sample_sigmas",)), (role_loader, ("load_dual_expert",)),
                             (comfy.latent_formats, (FOUR_SIX,)), (sd_schedulers, ("Scheduler", "schedulers_map")),
                             (comfy.samplers, ("SCHEDULER_HANDLERS", "SchedulerHandler", "calc_cond_batch"))):
            problems += [f"{owner.__name__} has no {name}" for name in names if not hasattr(owner, name)]
    except Exception as e:  # noqa: BLE001
        problems.append(f"{type(e).__name__}: {e}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


def family_of(p) -> str | None:
    """"Ideogram4" or "Ideogram46" when the loaded model is one, else None."""
    name = getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None)
    return name if name in (FOUR, FOUR_SIX) else None


# --- the prompts -----------------------------------------------------------------------------------------------------

_EXTRA_NETWORK = re.compile(r"<\w+:[^>]+>")


def repair(sources, processed: str) -> tuple[str, str]:
    """(the prompt the model gets, the same prompt with its <lora:...> tags). sources: the prompts processed may have
    been written as. A caption cut at its "#" colors is the caption as written again; anything else stays as it came.
    reForge has already taken the tags out of processed."""
    whole, tagged = processed, None
    for written in sources:
        if not isinstance(written, str):
            continue
        bare = _EXTRA_NETWORK.sub("", written)
        if tagged is None and bare.strip() == processed.strip():
            tagged = written
        if whole == processed:
            recovered = caption.recover_from_comments(bare, processed)
            if recovered != processed:
                whole, tagged = recovered, written
    whole = whole.strip()
    if settings.caption_check_enabled():
        whole = caption.prepare(whole)
    return whole, tagged if tagged is not None else whole


def repair_prompts(p) -> None:
    """Every prompt of this batch, first pass and hires fix, in place (the lists reForge encodes)."""
    _generation.update(tagged=[], edit_key=0)
    if family_of(p) is None:
        return
    first = int(getattr(p, "iteration", 0) or 0) * int(getattr(p, "batch_size", 1) or 1)
    # reForge cuts the comments out of hr_prompt itself, and keeps what it cut them from in unstripped_all_hr_prompts
    for attribute, written in (("prompts", ("unstripped_all_prompts", "all_prompts", "prompt")),
                               ("hr_prompts", ("unstripped_all_hr_prompts", "all_hr_prompts", "hr_prompt", "prompt"))):
        prompts = getattr(p, attribute, None)
        if not isinstance(prompts, list) or not prompts:
            continue
        for i, text in enumerate(prompts):
            sources = []
            for name in written:
                value = getattr(p, name, None)
                if isinstance(value, list):
                    value = value[min(first + i, len(value) - 1)] if value else None
                sources.append(value)
            if isinstance(text, str):
                prompts[i], tagged = repair(sources, text)
                _generation["tagged"].append(tagged)


# --- the schedule ----------------------------------------------------------------------------------------------------


def _handler(mu: float, std: float, alpha: float):
    def sigmas(model_sampling, steps):
        """ComfyUI's scheduler call; the size of the pass was recorded just before (_sample_sigmas)."""
        return schedule.sigmas(int(steps), *schedule._size, mu, std, alpha)

    return sigmas


def register_schedulers() -> None:
    """The Ideogram schedules in the Schedule type list (reForge's own list) and in ComfyUI's table, which reForge's
    native sampling reads."""
    import comfy.samplers
    from modules import sd_schedulers, shared

    hidden = getattr(getattr(shared, "opts", None), "hide_schedulers", None) or []
    every = getattr(sd_schedulers, "all_schedulers", None)
    for name, label, mu, std, alpha, *_ in schedule.PRESETS:
        comfy.samplers.SCHEDULER_HANDLERS[name] = comfy.samplers.SchedulerHandler(_handler(mu, std, alpha))
        if name not in comfy.samplers.SCHEDULER_NAMES:
            comfy.samplers.SCHEDULER_NAMES.append(name)
        if label in sd_schedulers.schedulers_map:
            continue  # a UI reload imports the script again
        aliases = list(schedule.ALIASES.get(name, ()))
        entry = sd_schedulers.Scheduler(name, label, schedule._function(mu, std, alpha), aliases=aliases)
        if isinstance(every, list):
            every.append(entry)
        if label not in hidden:
            sd_schedulers.schedulers.append(entry)
        sd_schedulers.schedulers_map.update({key: entry for key in (name, label, *aliases)})


def pass_size(p, family, latent) -> tuple[int, int]:
    """(width, height) of the pass that samples this latent: the hires one in the hires pass."""
    spatial = (getattr(family, "latent", None) or {}).get("spatial")
    if spatial and getattr(latent, "ndim", 0) >= 4:
        return latent.shape[-1] * spatial, latent.shape[-2] * spatial
    return int(p.width), int(p.height)


def follow_size(unet, name: str, width: int, height: int):
    """The unet whose schedule a type of Forge's own list is computed on: with the shift of the model's own mean at this
    size, unless the user set another shift than the family's."""
    import comfy.supported_models
    from modules_forge.comfy_recipes import model_advanced

    sampling = unet.get_model_object("model_sampling")
    usual = getattr(comfy.supported_models, name).sampling_settings.get("shift", 1.0)
    if abs(float(getattr(sampling, "shift", usual)) - float(usual)) > 1e-6:
        return unet
    _, _, mu, _, alpha, *_ = schedule.IDEOGRAM46 if name == FOUR_SIX else schedule.DEFAULT
    return model_advanced.model_sampling_sd3(unet, schedule.shift_of(width, height, mu, alpha),
                                             multiplier=sampling.multiplier)


def _sample_sigmas(original):
    @functools.wraps(original)
    def sample_sigmas(p, family, unet, latent, steps, sampler, scheduler, *args, **kwargs):
        name = getattr(family, "name", None)
        if name not in (FOUR, FOUR_SIX):
            return original(p, family, unet, latent, steps, sampler, scheduler, *args, **kwargs)
        width, height = pass_size(p, family, latent)
        schedule.set_size(width, height)
        if schedule.preset(scheduler) is None:
            unet = follow_size(unet, name, width, height)
        sigmas = original(p, family, unet, latent, steps, sampler, scheduler, *args, **kwargs)
        guidance.record_sigmas(sigmas)  # for the polish steps
        return sigmas

    sample_sigmas._ideogram_original = original
    return sample_sigmas


# --- Ideogram 4's guidance -------------------------------------------------------------------------------------------


def polish(model, x, timestep, uncond, cond, cond_scale, model_options, seed):
    """reForge's per-step hook (model_options["conditioning_modifiers"]): the polish guidance of the last steps."""
    if settings.polish_enabled() and cond_scale > 1.0:
        cond_scale = guidance.guidance_for(float(timestep.flatten()[0]), cond_scale)
    return model, x, timestep, uncond, cond, cond_scale, model_options, seed


def picture_alone(entry: dict) -> dict:
    """The negative prompt's conditioning without its text: ComfyUI's DiT then runs the picture's tokens alone."""
    kept = {k: v for k, v in (entry.get("model_conds") or {}).items() if k not in ("c_crossattn", "attention_mask")}
    return {"model_conds": kept, **({"uuid": entry["uuid"]} if "uuid" in entry else {})}


def unconditional_pass(patcher=None, delta=None):
    """ComfyUI's sampler_calc_cond_batch_function: the prompt on the main model, and the picture alone on the
    unconditional model (patcher), or on the main one with the unconditional LoRA (delta)."""
    import comfy.samplers

    def calculate(args):
        model, x, sigma, options = args["model"], args["input"], args["sigma"], args["model_options"]
        cond, uncond = args["conds"][0], args["conds"][1]
        out = comfy.samplers.calc_cond_batch(model, [cond, None], x, sigma, options)
        if not uncond:
            return out
        alone = [None, [picture_alone(uncond[0])]]  # second in the list: cond_or_uncond says 1 for it
        if patcher is not None:
            patcher.model.current_patcher = patcher
            return [out[0], comfy.samplers.calc_cond_batch(patcher.model, alone, x, sigma, options)[1]]
        with delta.applied(model.diffusion_model):
            return [out[0], comfy.samplers.calc_cond_batch(model, alone, x, sigma, options)[1]]

    return calculate


def load_unconditional(p, unet):
    """(patcher, None) for the unconditional model, (None, LoraDelta) for ostris' LoRA, (None, None) without either."""
    if not settings.ideogram_guidance_enabled():
        return None, None
    path = settings.unconditional_path()
    if not path:
        return None, None
    try:
        kind = guidance.classify(path)
        if kind == "lora":
            key = (path, os.path.getmtime(path), settings.unconditional_lora_strength())
            if _lora["key"] != key:
                from safetensors.torch import load_file

                _lora.update(key=key, delta=lora_delta.LoraDelta(load_file(path), key[2]))
                print(f"{TAG} unconditional LoRA {os.path.basename(path)}: {len(_lora['delta'])} layers")
            found = None, _lora["delta"]
        elif kind == "model":
            from modules import shared
            from modules_forge import role_loader

            # reForge keeps one second diffusion model per checkpoint (Wan's low-noise expert) and drops it with it
            _, patcher = role_loader.load_dual_expert(p.sd_model, path, p.sd_model.family, shared.opts.sd_unet_dtype)
            if settings.unconditional_loras_enabled() and unet.patches:
                # the same layers: the prompt's LoRAs as the main model has them
                patcher.patches = {key: list(value) for key, value in unet.patches.items()}
                patcher.patches_uuid = unet.patches_uuid
            found = patcher, None
        else:
            raise ValueError("neither an Ideogram 4 unconditional model nor a LoRA")
    except Exception as e:  # noqa: BLE001 - the generation goes on with the negative prompt
        print(f"{TAG} {os.path.basename(path)} could not be used, the negative prompt runs instead: {e}")
        settings.forget_unconditional(path)
        return None, None
    p.extra_generation_params[INFOTEXT] = os.path.splitext(os.path.basename(path))[0]
    return found


# --- LoRAs per box ---------------------------------------------------------------------------------------------------


class _TextEngine:
    """What regional_lora.py asks of Forge Neo's text engine, from reForge's: the caption's form and its tokens."""

    def __init__(self, clip):
        tokenizer = clip.tokenizer
        self.tokenizer = getattr(tokenizer, tokenizer.clip)  # ComfyUI's, whose .tokenizer is transformers'

    def prepare(self, line: str) -> str:
        return caption.prepare(line) if settings.caption_check_enabled() else line

    def token_ids(self, line: str) -> list[int]:
        from .native.template import chat

        return self.tokenizer.tokenizer(chat(self.prepare(line)), add_special_tokens=False)["input_ids"]


def _regional_pass(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, ref_latents=None,
                   **kwargs):
    """ComfyUI's DIFFUSION_MODEL wrapper: the weights of this pass's sequence while the DiT runs it."""
    dit, text = executor.class_obj, 0 if context is None else context.shape[1]
    grids = ()
    if ref_latents and getattr(dit, "ref_latent_proj", None) is not None:
        grids = tuple(((r.shape[-2] + 1) // 2, (r.shape[-1] + 1) // 2) for r in ref_latents)
        text = max(text - regional_lora.HEADER_TOKENS, 0)
    regional_lora.begin(dit, (text, x.shape[-2], x.shape[-1], grids), x.shape[0], transformer_options, x.device, x.dtype)
    try:
        return executor(x, timesteps, context, attention_mask, transformer_options, ref_latents=ref_latents, **kwargs)
    finally:
        regional_lora.end()


def keep_in_boxes(p, unet, other=None) -> bool:
    """The LoRAs tagged only inside elements of the batch's captions, kept in their boxes: in this model and in the
    unconditional one. Returns whether there is any."""
    regional_lora.release()
    if not settings.regional_lora_enabled() or not _generation["tagged"]:
        return False
    layouts, global_names = regional_lora.collect(_TextEngine(p.sd_model.forge_objects.clip), _generation["tagged"])
    specs = regional_lora.build_specs(layouts, global_names, unet.model) if layouts else []
    if not specs:
        return False
    import comfy.patcher_extension

    regional_lora.patch(unet.model.diffusion_model, specs, layouts, unet.load_device)
    if other is not None and other.patches:
        regional_lora.also(other.model.diffusion_model)
    unet.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "ideogram_regional", _regional_pass)
    p.extra_generation_params[regional_lora.INFOTEXT] = regional_lora.describe(specs)
    return True


def before_sampling(p) -> None:
    """Before reForge samples (it keeps this unet for the hires pass too)."""
    name = family_of(p)
    if name is None:
        return
    if name == FOUR_SIX:
        pictures = [x for x in getattr(p, "_reference_pixels", None) or () if hasattr(x, "detach")]
        _generation["edit_key"] = edit_noise.pictures_key(pictures)
    unet = p.sd_model.forge_objects.unet.clone()
    patcher = None
    guided = max(float(getattr(p, "cfg_scale", 1.0) or 1.0), float(getattr(p, "hr_cfg", 0.0) or 0.0)) > 1.0
    if name == FOUR and guided:
        unet.model_options["conditioning_modifiers"] = [*unet.model_options.get("conditioning_modifiers", []), polish]
        patcher, delta = load_unconditional(p, unet)
        if patcher is not None:
            unet.set_additional_models("ideogram_unconditional", [patcher])  # loaded with it for the sampling
        if patcher is not None or delta is not None:
            unet.set_model_sampler_calc_cond_batch_function(unconditional_pass(patcher, delta))
    try:
        keep_in_boxes(p, unet, patcher)
    except Exception as e:  # noqa: BLE001
        regional_lora.release()
        print(f"{TAG} LoRAs per box failed, the LoRAs stay global: {type(e).__name__}: {e}")
    p.sd_model.forge_objects.unet = unet


def finish() -> None:
    regional_lora.release()
    _generation.update(tagged=[], edit_key=0)


# --- registration ----------------------------------------------------------------------------------------------------


def mark_verified() -> None:
    """The extension's script in reForge's list of verified third-party scripts, for every family: it acts on Ideogram
    only, so reForge's "not verified with third-party scripts" notice need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:  # noqa: BLE001
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    if all(entry[0] != SCRIPT_TITLE.lower() for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((SCRIPT_TITLE.lower(), "*"),)


def hook_lora_keys() -> None:
    """LoRAs with "transformer." names, bare names or separate to_q / to_k / to_v (native/lora.py)."""
    import comfy.ldm.ideogram4.model
    import comfy.lora

    dit = comfy.ldm.ideogram4.model.Ideogram4Transformer2DModel
    comfy.lora.model_lora_keys_unet = lora._wrap(
        comfy.lora.model_lora_keys_unet, lambda model: isinstance(getattr(model, "diffusion_model", None), dit))


def hook_noise() -> None:
    """Every noise reForge samples from comes from comfy.sample.prepare_noise; it is only changed during an edit."""
    import comfy.sample

    if getattr(comfy.sample, "_ideogram_noise", False):
        return  # a UI reload imports the script again, and another extension may have wrapped the function since
    original = comfy.sample.prepare_noise

    @functools.wraps(original)
    def prepare_noise(*args, **kwargs):
        return edit_noise.shuffle(original(*args, **kwargs), _generation["edit_key"])

    comfy.sample.prepare_noise, comfy.sample._ideogram_noise = prepare_noise, True


def apply() -> None:
    import comfy.latent_formats
    import comfy.supported_models
    from modules import script_callbacks
    from modules_forge import family_hints, native_pipeline

    mark_verified()
    register_schedulers()
    hook_lora_keys()
    hook_noise()
    if getattr(native_pipeline.sample_sigmas, "_ideogram_original", None) is None:
        native_pipeline.sample_sigmas = _sample_sigmas(native_pipeline.sample_sigmas)
    # Ideogram's statistics over the FLUX.2 autoencoder, which ComfyUI gives to 4.6 only: 4 was trained on them too
    comfy.supported_models.Ideogram4.latent_format = comfy.latent_formats.Ideogram46
    script_callbacks.on_ui_settings(lambda: settings.register(OPTIONS))
    hints = family_hints.HINTS[FOUR]
    defaults = hints.setdefault("defaults", {})
    for key, value in DEFAULTS.items():
        defaults.setdefault(key, value)
    recipes = tuple(hints.get("recipes") or ())
    if MAGIC_PROMPT in family_hints.RECIPES and MAGIC_PROMPT not in recipes:
        hints["recipes"] = recipes + (MAGIC_PROMPT,)
    print(f"{TAG} reForge: Ideogram 4's guidance, schedules and latent statistics, JSON captions, LoRAs per box and "
          "Magic Prompt for Ideogram 4")
