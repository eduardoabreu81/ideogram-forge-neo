# Ideogram for Forge Neo and reForge
# Entry point: the WebUI imports every scripts/*.py at startup, before the UI and before any model loads, which is when
# the model gets registered in the checkpoint list. Any failure leaves the WebUI unchanged and says so in the console.

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False  # Forge Neo: the extension's own Ideogram engine
REFORGE = False  # reForge (Panchovix): reForge's own Ideogram, with what it lacks (forge_ideogram/reforge.py)

try:
    from forge_ideogram import reforge

    if reforge.available():
        _problems = reforge.check()
        if _problems:
            reforge.report(_problems)
        else:
            reforge.apply()
            REFORGE = True
    else:
        from forge_ideogram.native import compat

        _problems = compat.check()
        if _problems:
            compat.report(_problems)
        elif (_other := compat.other_backend()) is not None:
            compat.report_other(_other)
        else:
            from forge_ideogram.native import patches

            patches.apply()
            ENABLED = True
except Exception:
    print("[Ideogram] failed to enable, the WebUI is unchanged:")
    traceback.print_exc()

if REFORGE:
    from modules import scripts

    class IdeogramReforge(scripts.Script):
        """reForge, no UI: the captions before they are encoded, and Ideogram 4's guidance before the sampling."""

        def title(self):
            return reforge.SCRIPT_TITLE

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            return []

        def process_batch(self, p, *args, **kwargs):
            reforge.repair_prompts(p)

        def process_before_every_sampling(self, p, *args, **kwargs):
            reforge.before_sampling(p)

        def postprocess(self, p, processed, *args):
            reforge.finish()

if ENABLED:
    from modules import script_callbacks, scripts

    from forge_ideogram.native import sampling as _sampling

    script_callbacks.on_before_ui(_sampling.reset)
    script_callbacks.on_after_component(_sampling.capture)
    script_callbacks.on_script_unloaded(_sampling.reset)

    try:
        from forge_ideogram.native import presets as _presets

        _presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:  # noqa: BLE001 - the model still works without its UI preset
        print(f"[Ideogram] could not add its UI preset: {e}")

    def _api(demo, app):
        try:
            from forge_ideogram.native import api

            api.register(demo, app)
        except Exception:  # noqa: BLE001 - the extension works without its API route
            print("[Ideogram] the Magic Prompt API route could not be added:")
            traceback.print_exc()

    script_callbacks.on_app_started(_api)

    class IdeogramScript(scripts.Script):
        """Ideogram 4.6's own sampling settings and edit size (sampling.py), and snapback after an edit."""

        sorting_priority = 1

        def title(self):
            return "Ideogram"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            try:
                from forge_ideogram.native import ui

                return ui.build(is_img2img)
            except Exception:  # noqa: BLE001 - the rest of the page still builds
                print("[Ideogram] the Ideogram accordion could not be built:")
                traceback.print_exc()
                return []

        def process(self, p, *args):
            if not getattr(getattr(p, "sd_model", None), "is_ideogram", False):
                return
            try:
                from forge_ideogram.native import sampling

                sampling.apply_own_settings(p)
                sampling.apply_edit_size(p)
            except Exception:  # noqa: BLE001 - the job runs with the settings it was given
                print("[Ideogram] the model's own settings were not applied:")
                traceback.print_exc()

        def process_before_every_sampling(self, p, *args, **kwargs):
            if not getattr(getattr(p, "sd_model", None), "is_ideogram", False):
                return
            try:
                from forge_ideogram.native import regional_lora

                regional_lora.prepare(p)
            except Exception:  # noqa: BLE001 - the LoRAs stay global
                print("[Ideogram] regional LoRA failed; the LoRAs stay global:")
                traceback.print_exc()
            from forge_ideogram.native import edit_noise, references

            # an edit with the seed that made its picture (edit_noise.py)
            noise, key = kwargs.get("noise"), edit_noise.pictures_key(references.current(), 64.0)
            if key and noise is not None and getattr(p.sd_model, "ideogram_references", False):
                changed = getattr(p, "modified_noise", None)
                p.modified_noise = edit_noise.shuffle(noise if changed is None else changed, key)

        def postprocess_batch(self, p, *args, **kwargs):
            self._release()

        def postprocess(self, p, processed, *args):
            self._release()

        @staticmethod
        def _release():
            try:
                from forge_ideogram.native import regional_lora

                regional_lora.release()
            except Exception:  # noqa: BLE001
                traceback.print_exc()

        def postprocess_image(self, p, pp, *args):
            if not getattr(getattr(p, "sd_model", None), "is_ideogram", False):
                return
            try:
                from forge_ideogram.native import snapback

                snapback.postprocess_image(p, pp)
            except Exception:  # noqa: BLE001 - the picture as generated is still a result
                print("[Ideogram] snapback failed, the picture is left as generated:")
                traceback.print_exc()
