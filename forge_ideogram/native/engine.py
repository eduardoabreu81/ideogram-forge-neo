# Ideogram for Forge Neo
# The diffusion engine: text-to-image for both models, plain image-to-image on Forge's own path, and for Ideogram 4.6
# its reference pictures (the img2img picture first, then ImageStitch's), kept as latents the way Forge's FLUX.2
# engine keeps them and handed to the DiT through dynamic_args.ref_latents.

import torch
from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.misc.image_resize import resize_reference
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE

from . import guidance, latent_norm, lora, references, schedule, settings
from .model import TEXT_ENCODER, Ideogram
from .text_engine import IdeogramTextEngine

# the loader's model flags, set from substrings of the checkpoint's and the configuration folder's paths; none of them
# is Ideogram, and "klein" would swap the Automatic schedule for FLUX.2's
LOADER_FLAGS = ("kontext", "edit", "qwen21", "klein", "wan", "pid", "anima", "krea2", "moss")


# The loaded Ideogram engine, held until Forge has unloaded it (patches._hook_unload): Forge drops sd_model before it
# unloads the models, and keeps only weak references to them, so an engine with no other reference would be collected
# in between and leave a dead entry that breaks the unload (the next checkpoint change fails).
ALIVE: list = []


class IdeogramEngine(ForgeDiffusionEngine):
    matched_guesses = [Ideogram]
    # the (width, height) of the sampling pass about to run, until set_shift takes it (pass_size.py)
    ideogram_pass_size = None

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        ALIVE[:] = [self]

        clip = CLIP(model_dict={TEXT_ENCODER: huggingface_components["text_encoder"]},
                    tokenizer_dict={TEXT_ENCODER: huggingface_components["tokenizer"]})
        vae = VAE(model=huggingface_components["vae"], is_flux2=True)
        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None,
                                      k_predictor=self._get_predictor(), config=estimated_config)
        # Ideogram 4's polish guidance, step by step (guidance.py)
        modifiers = unet.model_options.setdefault("conditioning_modifiers", [])
        if guidance.conditioning_modifier not in modifiers:
            modifiers.append(guidance.conditioning_modifier)

        self.text_engine_ideogram = IdeogramTextEngine(text_encoder=getattr(clip.cond_stage_model, TEXT_ENCODER),
                                                       tokenizer=getattr(clip.tokenizer, TEXT_ENCODER))
        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        for flag in LOADER_FLAGS:
            if hasattr(dynamic_args, flag):
                setattr(dynamic_args, flag, False)
        self.is_ideogram = True
        # Ideogram 4.6 has the reference-picture inputs, Ideogram 4 does not
        self.ideogram_references = bool(getattr(huggingface_components["transformer"], "has_references", False))
        self.ideogram_version = "4.6" if self.ideogram_references else "4"
        lora.ensure_installed()
        print(f"[Ideogram] Ideogram {self.ideogram_version} loaded"
              + (": 12 steps, CFG 1, Euler, Schedule type Ideogram 4.6" if self.ideogram_references else ""))

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        if not getattr(prompt, "is_negative_prompt", False):
            # the references of this generation, the img2img picture first; kept whatever Enable Reference says (the
            # DiT reads the setting at every step, so switching it needs no new conditioning)
            refs = []
            if self.ideogram_references:
                refs = [*self.ref_latents]
                if self.ini_latent is not None:
                    refs.insert(0, self.ini_latent)
            self.ini_latent = None
            dynamic_args.ref_latents = references.within_budget(refs)
        return self.text_engine_ideogram(prompt)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        if not self.ideogram_references:
            return self._encode_first_stage(x)
        # a reference is the posterior's mean on the 32-pixel token grid: ImageStitch's at their own size (or Forge's
        # Maximum Side Length), the img2img picture lined up with the output
        if dynamic_args.is_referencing:
            if settings.references_at_own_size():
                picture = references.own_size(x[:1])
            else:
                picture = resize_reference(x[:1], references.MULTIPLE)
        else:
            picture = references.edited_picture(x[:1])
        with references.posterior_mean():
            self.store_reference(self._encode_first_stage(picture).cpu())
        if dynamic_args.is_referencing:
            return None
        return self._encode_first_stage(x)

    def _encode_first_stage(self, x: torch.Tensor):
        # the autoencoder hands out latents in its own statistics, the model reads Ideogram's (latent_norm.py)
        return latent_norm.from_autoencoder(super()._encode_first_stage(x), self.forge_objects.vae.first_stage_model)

    @torch.inference_mode()
    def decode_first_stage(self, x: torch.Tensor):
        return super().decode_first_stage(latent_norm.to_autoencoder(x, self.forge_objects.vae.first_stage_model))

    def set_shift(self, shift: float = None, width: int = None, height: int = None, *args, **kwargs):
        # Forge calls this before every sampling pass (Hires fix too); until 2026-12-13 with the pass's size, since then
        # without it, and pass_size.py has left it here. There is no Shift slider: the Ideogram schedule types read the
        # size themselves, and every other one runs on the predictor's shift, set to the same mean as the model's own
        # preset
        handed, self.ideogram_pass_size = self.ideogram_pass_size, None
        if not (width and height):
            width, height = handed or (1024, 1024)
        schedule.set_size(width, height)
        _, _, mu, _, alpha, *_ = schedule.IDEOGRAM46 if self.ideogram_references else schedule.DEFAULT
        shift = schedule.shift_of(width, height, mu, alpha)
        self.forge_objects.unet.model.predictor.set_parameters(shift=shift)
        # Ideogram 4's unconditional model, loaded with this one for the sampling (guidance.py)
        if not self.ideogram_references:
            unet = self.forge_objects.unet
            extra = [p for p in unet.extra_model_patchers_during_sampling if not getattr(p, "_ideogram", False)]
            for patcher in guidance.extra_patchers():
                patcher._ideogram = True
                extra.append(patcher)
            unet.extra_model_patchers_during_sampling = extra
        # what a newer Forge Neo writes as Shift / Hires Shift in the infotext, as its base set_shift returns it: None
        # without use_shift, which this engine leaves off (no Shift slider), so the infotext has no Shift, as with an
        # older Forge Neo
        return shift if self.use_shift else None

    def snapback_info(self, p, image):
        """For a stand-alone Snapback extension: what an edit restores from (snapback.edit_info), or None."""
        from . import snapback

        return snapback.edit_info(p, image)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        count = self.text_engine_ideogram.tokenize(prompt)
        return count, max(2048, count)
