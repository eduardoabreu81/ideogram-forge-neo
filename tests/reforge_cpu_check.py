"""reForge CPU check of Ideogram 4's guidance, schedules, captions and LoRAs per box (no weights, no GPU).
Not part of the pytest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import contextlib
import copy
import json
import os
import sys
import tempfile
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import comfy.cli_args  # noqa: E402
import torch  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.supported_models  # noqa: E402
from modules import initialize  # noqa: E402

initialize.imports()
from modules import shared_init  # noqa: E402

shared_init.initialize()
import comfy.latent_formats  # noqa: E402
import comfy.lora  # noqa: E402
import comfy.model_base  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
from comfy.text_encoders.ideogram4 import Ideogram4Qwen3VLTokenizer  # noqa: E402
from modules import sd_schedulers  # noqa: E402
from modules_forge import (  # noqa: E402
    families,
    family_controls,
    family_ui,
    native_pipeline,
    prompt_route,
    role_loader,
    sampling_host,
)
from modules_forge.comfy_recipes import ideogram4 as comfy_ideogram  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from forge_ideogram import reforge  # noqa: E402
from forge_ideogram.native import guidance, regional_lora, schedule, settings, template  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
reforge.apply()
reforge.apply()


def family_now(cls=comfy.supported_models.Ideogram4, **config):
    return families.describe(cls({"image_model": "ideogram4", **config}))


family = family_now()
check("family defaults: Ideogram 4's", {k: family.defaults.get(k) for k in reforge.DEFAULTS} == reforge.DEFAULTS)
check("Ideogram 4 takes Ideogram's latent statistics", comfy.supported_models.Ideogram4.latent_format is comfy.latent_formats.Ideogram46)
check("reForge shows its prompt enhancer for Ideogram 4", family_ui.prompt_recipe_name(family) == reforge.MAGIC_PROMPT and family.recipes.count(reforge.MAGIC_PROMPT) == 1)
labels = [x[1] for x in schedule.PRESETS]
check("each schedule listed once", all([s.label for s in sd_schedulers.schedulers].count(x) == 1 and x in native_pipeline.schedulers() for x in labels))
check("reForge prefers Ideogram 4 Default", family_controls.preferred_sampler(family, (["Euler"], ["Simple", "Ideogram 4 Default"]))[1] == "Ideogram 4 Default")

# --- a tiny Ideogram 4 (the real ComfyUI class) and its unconditional twin
TINY = dict(num_layers=2, num_attention_heads=2, attention_head_dim=16, intermediate_size=24, adaln_dim=8, llm_features_dim=12, mrope_section=[4, 2, 2])


def tiny(seed, **extra):
    config = comfy.supported_models.Ideogram4({"image_model": "ideogram4"})
    config.unet_config = {**config.unet_config, **TINY, **extra}
    config.optimizations = {}
    config.set_inference_dtype(torch.float32, None)
    config.custom_operations = comfy.ops.disable_weight_init
    model = comfy.model_base.Ideogram4(config, device=torch.device("cpu"))
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter in model.diffusion_model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.2)
    return comfy.model_patcher.ModelPatcher(model.eval(), torch.device("cpu"), torch.device("cpu"))


main, other = tiny(0), tiny(1)
tokenizer = Ideogram4Qwen3VLTokenizer()
options = {"ideogram_unconditional": settings.NONE}
settings._get = lambda name: options.get(name, settings.OPTIONS[name][0])
clip = types.SimpleNamespace(tokenizer=tokenizer)


def job(**extra):
    unet = extra.pop("unet", main)
    sd_model = types.SimpleNamespace(family=family, forge_objects=types.SimpleNamespace(unet=unet, clip=clip))
    return types.SimpleNamespace(**{**dict(sd_model=sd_model, extra_generation_params={}, cfg_scale=7.0, hr_cfg=0, width=1344, height=768, seeds=[42], iteration=0, batch_size=1,
                                           prompts=["a"], prompt="a", variant_recipes=None, variant_recipe=None, recipes=None, shift=None, scripts=None), **extra})


# --- the schedules, through reForge's own function
for label, (w, h) in (("ideogram4_default", (1344, 768)), ("ideogram4_turbo", (1024, 1024)), ("ideogram4_quality", (2048, 2048))):
    entry = schedule.preset(label)
    latent = torch.zeros(1, 128, h // 16, w // 16)
    sigmas = native_pipeline.sample_sigmas(job(width=64, height=64), family, main, latent, entry[5], "euler", label)
    check(f"{label} at {w}x{h}: ComfyUI's Ideogram schedule", torch.allclose(sigmas, comfy_ideogram.ideogram4_sigmas(entry[5], w, h, entry[2], entry[3], entry[4])))
simple = [native_pipeline.sample_sigmas(job(), family, main, torch.zeros(1, 128, s // 16, s // 16), 20, "euler", "simple") for s in (512, 2048)]
check("Simple follows the size: more noise for a larger picture", (simple[1][1:-1] > simple[0][1:-1]).all(), f"{float(simple[0][10]):.3f} / {float(simple[1][10]):.3f}")
check("and the model keeps its own sampling", main.get_model_object("model_sampling").shift == 1.0)
half = native_pipeline.sample_sigmas(job(), family, main, torch.zeros(1, 128, 48, 84), 20, "euler", "ideogram4_default", denoise=0.5)
check("denoise 0.5: the last 20 of 40 steps", len(half) == 21 and torch.allclose(half, comfy_ideogram.ideogram4_sigmas(40, 1344, 768, 0.0, 1.75, 0.5)[-21:]))

# --- the guidance: reForge's native sampling against the formula, step by step
TEXT = torch.randn(1, 9, 12, generator=torch.Generator().manual_seed(3))
NEGATIVE = torch.randn(1, 4, 12, generator=torch.Generator().manual_seed(4))


def sample(p, steps=20, latent=(8, 8), text=TEXT, cfg=7.0):
    reforge.before_sampling(p)
    unet = p.sd_model.forge_objects.unet
    empty = torch.zeros(1, 128, *latent)
    noise = torch.randn(empty.shape, generator=torch.Generator().manual_seed(5))
    sigmas = native_pipeline.sample_sigmas(p, family, unet, empty, steps, "euler", "ideogram4_default")
    out = sampling_host.sample_native(unet, [[text, {}]], [[NEGATIVE, {}]], empty, seed=42, sampler="euler", steps=steps, sigmas=sigmas, cfg=cfg, noise=noise, p=p)
    reforge.finish()
    return out, noise, sigmas


@torch.no_grad()
def by_hand(noise, sigmas, cond, uncond, scales, text=TEXT):
    """Euler on v = w * v_cond + (1 - w) * v_uncond, uncond: a function of (x, t)."""
    x = noise * sigmas[0]
    for i, w in enumerate(scales):
        t = sigmas[i].reshape(1)
        v = cond(x, t, context=text) * w + (1 - w) * uncond(x, t)
        x = x + v * (sigmas[i + 1] - sigmas[i])
    return comfy.latent_formats.Ideogram46().process_out(x)


MAIN, OTHER = copy.deepcopy(main.model.diffusion_model), copy.deepcopy(other.model.diffusion_model)
close = lambda a, b: torch.allclose(a, b, atol=2e-3, rtol=2e-3)  # noqa: E731
POLISHED = [7.0] * 18 + [3.0] * 2

p = job()
out, noise, sigmas = sample(p)
check("no unconditional weights: the negative prompt, with the polish steps", close(out, by_hand(noise, sigmas, MAIN, lambda x, t: MAIN(x, t, context=NEGATIVE), POLISHED)))
options["ideogram_polish"] = False
check("polish off: CFG 7 to the end", close(sample(job())[0], by_hand(noise, sigmas, MAIN, lambda x, t: MAIN(x, t, context=NEGATIVE), [7.0] * 20)))
options["ideogram_polish"] = True

loaded = []
settings.unconditional_path = lambda: "ideogram4_unconditional.safetensors"
guidance.classify = lambda path: "model"
role_loader.load_dual_expert = lambda sd_model, path, fam, dtype: loaded.append(path) or (path, other.clone())
p = job()
out, noise, sigmas = sample(p)
check("unconditional model: the picture alone on the second model", close(out, by_hand(noise, sigmas, MAIN, lambda x, t: OTHER(x, t, context=None), POLISHED)))
check("the infotext names it", p.extra_generation_params.get(reforge.INFOTEXT) == "ideogram4_unconditional")
check("reForge's own unet is left as it was", "sampler_calc_cond_batch_function" not in main.model_options and not main.model_options.get("conditioning_modifiers"))
before = len(loaded)
sample(job(cfg_scale=1.0), cfg=1.0)
check("CFG 1: no second model", len(loaded) == before)

# a LoRA of every kind of layer
RANK = 3
LAYERS = ("llm_cond_proj", "input_proj", "layers.0.attention.qkv", "layers.1.feed_forward.w2", "final_layer.linear")
torch.manual_seed(7)
pairs = {}
for path in LAYERS:
    module = MAIN.get_submodule(path)
    pairs[path] = torch.randn(module.out_features, RANK) * 0.15, torch.randn(RANK, module.in_features) * 0.15
folder = tempfile.mkdtemp()
lora_file = os.path.join(folder, "style.safetensors")
save_file({f"transformer.{path}.{name}.weight": t.clone() for path, (up, down) in pairs.items() for name, t in (("lora_B", up), ("lora_A", down))}, lora_file)


def merged(dit):
    out = copy.deepcopy(dit)
    with torch.no_grad():
        for path, (up, down) in pairs.items():
            out.get_submodule(path).weight += up @ down
    return out


def with_lora(patcher):
    found, _ = comfy.sd.load_lora_for_models(patcher, None, comfy.utils.load_torch_file(lora_file), 1.0, 0.0)
    return found


styled = with_lora(main)
check('a LoRA with "transformer." names reaches every layer', len(styled.patches) == len(LAYERS), str(len(styled.patches)))
out, noise, sigmas = sample(job(unet=styled))
M, N = merged(MAIN), merged(OTHER)
check("the prompt's LoRA acts in both models", close(out, by_hand(noise, sigmas, M, lambda x, t: N(x, t, context=None), POLISHED)))
options["ideogram_unconditional_loras"] = False
check("or in the main one only", close(sample(job(unet=styled))[0], by_hand(noise, sigmas, M, lambda x, t: OTHER(x, t, context=None), POLISHED)))
options["ideogram_unconditional_loras"] = True
check("a generation without it gets the clean models back", close(sample(job())[0], by_hand(noise, sigmas, MAIN, lambda x, t: OTHER(x, t, context=None), POLISHED)))

guidance.classify = lambda path: "lora"
settings.unconditional_path = lambda: lora_file
out, noise, sigmas = sample(job())
check("unconditional LoRA: only in the unconditional pass", close(out, by_hand(noise, sigmas, MAIN, lambda x, t: M(x, t, context=None), POLISHED)))
check("and no hook is left on the model", not any(m._forward_hooks for m in main.model.diffusion_model.modules()))

# --- captions
CAPTION = {"compositional_deconstruction": {"background": "a beach", "elements": [{"desc": "a surfer <lora:style:1>", "type": "obj", "bbox": [0, 0, 1000, 500]}, {"type": "obj", "bbox": [0, 500, 1000, 1000], "desc": "a dog"}]},
           "high_level_description": "A #F2E3C6 poster", "style_description": {"aesthetics": "x", "lighting": "y", "medium": "z", "art_style": "w", "color_palette": ["#f2e3c6", "#1F5F8B"]}}
written = json.dumps(CAPTION)
cut = reforge._EXTRA_NETWORK.sub("", written).split("#")[0]
p = job(prompts=[cut], prompt=written, all_prompts=[cut], unstripped_all_prompts=[written])
reforge.repair_prompts(p)
body = json.loads(p.prompts[0])
check("a caption cut at its # colors is whole again, in Ideogram's order", list(body) == ["high_level_description", "style_description", "compositional_deconstruction"] and body["style_description"]["color_palette"] == ["#F2E3C6", "#1F5F8B"])
check("without its LoRA tags", "<lora" not in p.prompts[0])
for text in ("a plain prompt, 50% off", "  spaces around "):
    q = job(prompts=[text], prompt=text)
    reforge.repair_prompts(q)
    check(f"{text!r} goes through", q.prompts[0] == text.strip())
tokens = tokenizer.tokenize_with_weights(p.prompts[0])["qwen3vl_8b"][0]
engine = reforge._TextEngine(clip)
check("the LoRAs' tokens are the encoder's", [t[0] for t in tokens] == list(engine.token_ids(regional_lora.regional.strip_networks(written))), f"{len(tokens)} tokens")
check("ComfyUI's chat turn is the extension's", tokenizer.llama_template == template.TEMPLATE)

# --- LoRAs per box, in both models
guidance.classify = lambda path: "model"
settings.unconditional_path = lambda: "ideogram4_unconditional.safetensors"
regional_lora._lora_file = lambda name: lora_file
p = job(unet=styled, prompts=[cut], prompt=written, all_prompts=[cut], unstripped_all_prompts=[written])
reforge.repair_prompts(p)
text = torch.randn(1, len(tokens), 12, generator=torch.Generator().manual_seed(8))
seen = []
original_begin = regional_lora.begin
regional_lora.begin = lambda dit, layout, rows, options_, *a: seen.append((layout[0], regional_lora.rows_cond(options_, rows), original_begin(dit, layout, rows, options_, *a), regional_lora.state.weights.clone())) or seen[-1][2]
torch.manual_seed(0)
out, noise, sigmas = sample(p, text=text)
regional_lora.begin = original_begin
check("a LoRA tagged in one element is kept in its box", "style: box 1" in p.extra_generation_params.get(regional_lora.INFOTEXT, ""))
check("in both passes of every step", len(seen) == 40 and all(x[2] for x in seen) and {x[0] for x in seen} == {0, len(tokens)})
grid = seen[0][3][0, 0, -64:].reshape(8, 8)
check("its box is the left half", bool((grid[:, :3] == 1).all() and (grid[:, 5:] == 0).all()))
alone = next(x for x in seen if x[0] == 0)
check("the pass on the picture alone has its box too", alone[1] == [False] and torch.equal(alone[3][0, 0].reshape(8, 8), grid))
whole = by_hand(noise, sigmas, M, lambda x, t: N(x, t, context=None), POLISHED, text)
none = by_hand(noise, sigmas, MAIN, lambda x, t: OTHER(x, t, context=None), POLISHED, text)
check("the picture is neither the LoRA everywhere nor nowhere", not close(out, whole) and not close(out, none))
check("no hook is left", not any(m._forward_hooks for d in (main, other) for m in d.model.diffusion_model.modules()))

# --- the starting noise of an Ideogram 4.6 edit
import comfy.sample  # noqa: E402

six = family_now(comfy.supported_models.Ideogram46, ref_in_channels=512)
plain = comfy.sample.prepare_noise(torch.zeros(1, 128, 8, 8), 42)


def noise_of(family_, pictures):
    q = job(_reference_pixels=pictures, cfg_scale=1.0)
    q.sd_model.family = family_
    reforge.repair_prompts(q)
    reforge.before_sampling(q)
    out = comfy.sample.prepare_noise(torch.zeros(1, 128, 8, 8), 42)
    reforge.finish()
    return out


photo, other_photo = torch.rand(1, 64, 64, 3), torch.rand(1, 64, 64, 3)
edited = noise_of(six, [photo])
check("an edit: the noise shuffled, the same each time", not torch.equal(edited, plain) and torch.equal(edited, noise_of(six, [photo])))
check("another picture: another order", not torch.equal(edited, noise_of(six, [other_photo])))
check("no pictures, or another family: reForge's noise", torch.equal(plain, noise_of(six, None)) and torch.equal(plain, noise_of(family, [photo])))
check("after it: reForge's noise again", torch.equal(plain, comfy.sample.prepare_noise(torch.zeros(1, 128, 8, 8), 42)))

# another family is left alone
sd15 = types.SimpleNamespace(family=types.SimpleNamespace(name="Krea2"), forge_objects=types.SimpleNamespace(unet="unet"))
q = job(sd_model=sd15, prompts=[cut], prompt=written)
reforge.repair_prompts(q)
reforge.before_sampling(q)
check("other families: prompts and model untouched", q.prompts == [cut] and q.sd_model.forge_objects.unet == "unet")

with contextlib.suppress(Exception):
    prompt_route.route(None)
print("\nRESULT: " + ("ALL PASS" if ok else "FAILURES"))
sys.exit(0 if ok else 1)
