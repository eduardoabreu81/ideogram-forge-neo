"""Schedules, latent statistics, captions, guidance, detection, key layouts and LoRA keys, on CPU without Forge."""

import gzip
import json
import math
import runpy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_ideogram.native import (  # noqa: E402  # noqa: E402
    caption,
    checkpoints,
    detect,
    guidance,
    latent_norm,
    lora,
    references,
    schedule,
    snapback,
)
from forge_ideogram.native import transformer as T  # noqa: E402

REF = ROOT / ".ref"
HEADERS = json.load(gzip.open(ROOT / "tests" / "fixtures" / "headers.json.gz", "rt", encoding="utf-8"))


# --- schedules


def _official_sigmas(steps, width, height, mu, std, alpha):
    """pipeline_ideogram4(_6).__call__: t at step_intervals, Forge's sigma = 1 - t, descending, last forced to 0."""
    mean = mu + alpha * math.log(width * height / (512 * 512))
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32).to(torch.float64)
    z = torch.special.ndtri(u)
    t = 1 - torch.special.expit(mean + std * z)
    t = t.clamp(1.0 / (1 + math.exp(9.0)), 1.0 / (1 + math.exp(-7.5)))
    sig = (1 - t.to(torch.float32)).flip(0)
    sig[-1] = 0
    return sig


@pytest.mark.parametrize("entry", schedule.PRESETS)
@pytest.mark.parametrize("size", [(1024, 1024), (768, 1344), (2048, 2048)])
def test_schedules_follow_the_reference(entry, size):
    _, _, mu, std, alpha, steps, _ = entry
    ours = schedule.sigmas(steps, *size, mu, std, alpha)
    torch.testing.assert_close(ours, _official_sigmas(steps, *size, mu, std, alpha), rtol=1e-5, atol=1e-6)
    assert ours[0] > 0.99 and ours[-1] == 0 and bool((ours[:-1] > ours[1:]).all())


def test_presets_are_ideograms():
    by_name = {e[0]: e for e in schedule.PRESETS}
    assert by_name["ideogram4_default"][2:6] == (0.0, 1.75, 0.5, 20)
    assert by_name["ideogram4_turbo"][2:6] == (0.5, 1.75, 0.5, 12)
    assert by_name["ideogram4_quality"][2:6] == (0.0, 1.5, 0.5, 48)
    assert by_name["ideogram46"][2:7] == (1.25, 2.25, 0.25, 12, 1.0)
    assert schedule.preset("Ideogram 4 Edit")[0] == "ideogram46"


# --- latent statistics


@pytest.mark.skipif(not (REF / "ideogram4.6").exists(), reason="reference sources not cloned")
def test_latent_tables_are_ideograms():
    ns = runpy.run_path(str(REF / "ideogram4.6" / "src" / "ideogram4" / "latent_norm.py"))
    assert latent_norm.LATENT_SHIFT == tuple(ns["LATENT_SHIFT"])
    assert latent_norm.LATENT_SCALE == tuple(ns["LATENT_SCALE"])


class _VAE:
    def __init__(self):
        self.bn = torch.nn.BatchNorm2d(128, affine=False)
        self.bn.running_mean.uniform_(-0.5, 0.5)
        self.bn.running_var.uniform_(0.5, 2.0)
        self.bn_eps = 1e-4


def test_latent_norm_round_trip_and_token_order():
    vae = _VAE()
    x = torch.randn(1, 128, 3, 5)
    back = latent_norm.from_autoencoder(latent_norm.to_autoencoder(x, vae), vae)
    torch.testing.assert_close(back, x, rtol=1e-5, atol=1e-5)
    # in the token's order (patch row, patch column, channel), raw = z * scale + shift
    tokens = T.to_tokens(latent_norm.to_autoencoder(x, vae) * torch.sqrt(vae.bn.running_var + 1e-4).view(1, -1, 1, 1)
                         + vae.bn.running_mean.view(1, -1, 1, 1))
    expected = T.to_tokens(x) * torch.tensor(latent_norm.LATENT_SCALE) + torch.tensor(latent_norm.LATENT_SHIFT)
    torch.testing.assert_close(tokens, expected, rtol=1e-4, atol=1e-4)


# --- references


def test_reference_sizes_follow_the_pipeline():
    assert references.snap_size(1000, 750) == (992, 736)
    assert references.snap_size(10, 10) == (32, 32)
    w, h = references.snap_size(8000, 6000)
    assert w * h <= references.MAX_PIXELS and w % 32 == 0 and h % 32 == 0
    x = torch.rand(1, 3, 100, 70) * 2 - 1
    padded = references.edited_picture(x)
    assert padded.shape[-2:] == (128, 96) and torch.equal(padded[..., :100, :70], x)


def test_reference_budget():
    big = torch.zeros(1, 128, 64, 64)  # 1024 x 1024: 1024 tokens
    assert references.tokens_of(big) == 1024
    assert len(references.within_budget([big] * 25)) == 20


# --- captions


def test_caption_order_palette_and_bbox():
    raw = {"compositional_deconstruction": {"elements": [
        {"desc": "a cat", "bbox": [10.4, 20, 500.6, 1200], "type": "obj", "color_palette": ["ff00aa"]},
        {"text": "HELLO", "type": "text", "desc": "title"}], "background": "white"},
        "style_description": {"medium": "photograph", "photo": "35mm", "aesthetics": "clean", "lighting": "soft",
                              "color_palette": ["#abcdef"]},
        "high_level_description": "a cat under a title"}
    out = caption.normalize(raw)
    assert list(out) == list(caption.TOP)
    assert list(out["style_description"]) == ["aesthetics", "lighting", "photo", "medium", "color_palette"]
    assert out["style_description"]["color_palette"] == ["#ABCDEF"]
    first, second = out["compositional_deconstruction"]["elements"]
    assert list(first) == ["type", "bbox", "desc", "color_palette"] and first["bbox"] == [10, 20, 501, 1000]
    assert first["color_palette"] == ["#FF00AA"]
    assert list(second) == ["type", "text", "desc"]
    assert caption.check(out) == []


def test_prepare_keeps_text_after_and_plain_prompts():
    text = '{"compositional_deconstruction":{"elements":[],"background":"sky"}} trigger, words'
    assert caption.prepare(text) == '{"compositional_deconstruction":{"background":"sky","elements":[]}} trigger, words'
    assert caption.prepare("a plain prompt {not json") == "a plain prompt {not json"
    assert caption.is_json(' {"a": 1}') and not caption.is_json("text {}")


def test_instruction_caption_order():
    raw = {"instruction_caption": {"content_change_instructions": [{"desc": "make it blue", "type": "color"}],
                                   "high_level_instruction": "recolor", "content_that_stay_the_same": [],
                                   "style_change_instructions": [], "style_that_stay_the_same": []}}
    out = caption.normalize(raw)
    assert list(out["instruction_caption"]) == list(caption.INSTRUCTION)
    assert list(out["instruction_caption"]["content_change_instructions"][0]) == ["type", "desc"]
    assert caption.check(out) == []


def test_boxes_to_grid_and_back():
    bbox = caption.to_grid(100, 50, 200, 300, 1000, 800)
    assert bbox == [62, 100, 438, 300]
    x, y, w, h = caption.from_grid(bbox, 1000, 800)
    assert abs(x - 100) < 1 and abs(w - 200) < 1 and abs(y - 50) < 1 and abs(h - 300) < 1.5


# --- guidance


@pytest.mark.parametrize("steps,polish", [(12, 1), (20, 2), (48, 3), (30, 2), (4, 1)])
def test_polish_steps_follow_the_presets(steps, polish):
    assert guidance.polish_steps(steps) == polish


def test_guidance_schedule():
    sigmas = schedule.sigmas(20, 1024, 1024, 0.0, 1.75, 0.5).tolist()
    values = [guidance.guidance_for(s, 7.0, sigmas) for s in sigmas[:-1]]
    assert values == [7.0] * 18 + [3.0] * 2
    assert guidance.guidance_for(sigmas[19], 2.5, sigmas) == 2.5  # below the polish value: left alone
    assert guidance.guidance_for(0.123456, 7.0, sigmas) == 7.0  # not on the schedule: left alone


def _tiny(ref_in=0, stacked_qkv=True):
    torch.manual_seed(0)
    dit = T.IdeogramDiT(num_layers=1, num_attention_heads=2, attention_head_dim=16, intermediate_size=24,
                        adaln_dim=8, llm_features_dim=12, mrope_section=(4, 2, 2), ref_in_channels=ref_in,
                        stacked_qkv=stacked_qkv)
    return dit.eval()


def test_lora_delta_equals_merged_weights():
    dit = _tiny()
    torch.manual_seed(5)
    tensors = {}
    for layer in ("layers.0.attention.qkv", "layers.0.feed_forward.w2", "input_proj"):
        module = dict(dit.named_modules())[layer]
        tensors[f"diffusion_model.{layer}.lora_A.weight"] = torch.randn(3, module.in_features) * 0.1
        tensors[f"diffusion_model.{layer}.lora_B.weight"] = torch.randn(module.out_features, 3) * 0.1
    delta = guidance.LoraDelta(tensors)
    x, sigma = torch.randn(1, 128, 2, 2), torch.tensor([0.5])
    with delta.applied(dit):
        hooked = dit.compute(x, sigma, None, {}, image_only=True)
    plain = dit.compute(x, sigma, None, {}, image_only=True)
    merged = _tiny()
    with torch.no_grad():
        for layer in ("layers.0.attention.qkv", "layers.0.feed_forward.w2", "input_proj"):
            a = tensors[f"diffusion_model.{layer}.lora_A.weight"]
            b = tensors[f"diffusion_model.{layer}.lora_B.weight"]
            dict(merged.named_modules())[layer].weight += b @ a
    torch.testing.assert_close(hooked, merged.compute(x, sigma, None, {}, image_only=True), rtol=1e-4, atol=1e-5)
    assert not torch.allclose(hooked, plain)
    # the hooks are gone after the pass
    torch.testing.assert_close(dit.compute(x, sigma, None, {}, image_only=True), plain)


def test_lora_on_split_projections():
    """ostris' LoRA is trained on a stacked qkv; a file with separate to_q/k/v takes a third of B each."""
    stacked, split = _tiny(), _tiny(stacked_qkv=False)
    with torch.no_grad():
        q, k, v = stacked.layers[0].attention.qkv.weight.chunk(3)
        split.load_state_dict({k_: v_ for k_, v_ in stacked.state_dict().items() if ".qkv." not in k_}, strict=False)
        split.layers[0].attention.to_q.weight.copy_(q)
        split.layers[0].attention.to_k.weight.copy_(k)
        split.layers[0].attention.to_v.weight.copy_(v)
    torch.manual_seed(6)
    tensors = {"diffusion_model.layers.0.attention.qkv.lora_A.weight": torch.randn(2, 32) * 0.1,
               "diffusion_model.layers.0.attention.qkv.lora_B.weight": torch.randn(96, 2) * 0.1}
    delta = guidance.LoraDelta(tensors)
    x, sigma = torch.randn(1, 128, 2, 2), torch.tensor([0.3])
    with delta.applied(stacked):
        a = stacked.compute(x, sigma, None, {}, image_only=True)
    with delta.applied(split):
        b = split.compute(x, sigma, None, {}, image_only=True)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_ostris_lora_reaches_every_layer():
    header = HEADERS["ideogram_4_unconditional_lora_r16.safetensors"]
    tensors = {k: torch.zeros(v["shape"]) for k, v in header.items() if "layers." not in k or ".layers.0." in k}
    delta = guidance.LoraDelta(tensors)
    dit = _tiny()
    dit.layers[0].attention.qkv = torch.nn.Linear(4608, 13824, bias=False, device="meta")
    names = {n for n, _ in dit.named_modules()}
    reached = {layer for layer in delta.pairs if layer in names}
    assert reached == set(delta.pairs), set(delta.pairs) - reached


def test_route_splits_cond_and_uncond(monkeypatch):
    dit = _tiny()
    weights = guidance.Unconditional()
    weights.kind, weights.lora = "lora", guidance.LoraDelta({})
    monkeypatch.setattr(guidance, "current", lambda: weights)
    torch.manual_seed(7)
    x = torch.randn(2, 128, 2, 2)
    sigma = torch.tensor([0.6, 0.6])
    context = torch.randn(2, 5, 12)
    out = dit(x, sigma, context, {"cond_or_uncond": [0, 1]})
    torch.testing.assert_close(out[:1], dit.compute(x[:1], sigma[:1], context[:1], {}))
    torch.testing.assert_close(out[1:], dit.compute(x[1:], sigma[1:], None, {}, image_only=True))
    # Ideogram 4.6 never routes
    assert guidance.route(_tiny(512), x, sigma, context, {"cond_or_uncond": [0, 1]}) is None


# --- detection and layouts


def test_detects_the_comfy_files_from_headers():
    for name in ("ideogram4_int8_convrot.safetensors", "ideogram4_unconditional_int8_convrot.safetensors"):
        header = HEADERS[name]
        assert detect.kind_of_header(header) == detect.IDEOGRAM_4
        config = detect.detect(header)
        assert config == {"image_model": "ideogram", "in_channels": 128, "num_layers": 34, "num_attention_heads": 18,
                          "attention_head_dim": 256, "intermediate_size": 12288, "adaln_dim": 512,
                          "llm_features_dim": 53248, "ref_in_channels": 0, "stacked_qkv": True, "stacked_ffn": False}
    with_refs = dict(HEADERS["ideogram4_int8_convrot.safetensors"])
    with_refs["ref_latent_proj.weight"] = {"shape": [4608, 512], "dtype": "BF16"}
    assert detect.kind_of_header(with_refs) == detect.IDEOGRAM_46
    assert detect.detect(with_refs)["ref_in_channels"] == 512
    assert detect.kind_of_header(HEADERS["qwen3vl_8b_fp8_scaled.safetensors"]) is None


def test_text_encoder_check_accepts_the_comfy_file():
    header = HEADERS["qwen3vl_8b_fp8_scaled.safetensors"]
    checkpoints.check_text_encoder({k: torch.empty(v["shape"], device="meta") for k, v in header.items()})
    with pytest.raises(ValueError):
        checkpoints.check_text_encoder({"x": torch.zeros(1)})


def test_diffusers_layout_is_stacked():
    torch.manual_seed(8)
    sd = {f"layers.{i}.attention.{p}.weight": torch.randn(4, 6) for i in range(2) for p in checkpoints.PARTS}
    sd.update({f"layers.{i}.attention.to_out.0.weight": torch.randn(6, 4) for i in range(2)})
    sd["layers.0.attention.comfy_attention.config"] = torch.zeros(3)
    original = {k: v.clone() for k, v in sd.items()}
    assert checkpoints.to_native_layout(sd) == {"stacked_qkv": True}
    assert torch.equal(sd["layers.1.attention.qkv.weight"],
                       torch.cat([original[f"layers.1.attention.{p}.weight"] for p in checkpoints.PARTS]))
    assert "layers.0.attention.o.weight" in sd and not any("comfy_attention" in k or "to_" in k for k in sd)


def test_unstackable_layout_stays_split():
    sd = {f"layers.0.attention.{p}.weight": torch.zeros(4, 6, dtype=torch.int8) for p in checkpoints.PARTS}
    assert checkpoints.to_native_layout(sd) == {"stacked_qkv": False}


def test_lora_keys_cover_trainers_and_diffusers_names():
    dit = _tiny()
    state = {f"diffusion_model.{k}": v for k, v in dit.state_dict().items()}
    keys = lora.lora_keys(state)
    assert keys["transformer.layers.0.attention.qkv"] == "diffusion_model.layers.0.attention.qkv.weight"
    assert keys["lora_unet_layers_0_feed_forward_w2"] == "diffusion_model.layers.0.feed_forward.w2.weight"
    assert keys["transformer.layers.0.attention.to_k"] == ("diffusion_model.layers.0.attention.qkv.weight", (0, 32, 32))
    assert keys["layers.0.attention.to_out.0"] == "diffusion_model.layers.0.attention.o.weight"


# --- snapback


def test_snapback_restores_unchanged_pixels():
    from PIL import Image

    pytest.importorskip("cv2")
    import numpy as np

    rng = np.random.default_rng(0)
    original = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    edited = np.clip(original.astype(int) + rng.integers(-3, 4, original.shape), 0, 255).astype(np.uint8)
    edited[40:80, 40:80] = [255, 0, 0]
    out = np.asarray(snapback.diff_snapback(Image.fromarray(edited), Image.fromarray(original), change_thr=15,
                                            blur=8, feather=20, shade_match=True))
    assert (out[:10, :10] == original[:10, :10]).all()
    assert (np.abs(out[55:65, 55:65].astype(int) - [255, 0, 0]) < 40).all()


def test_detects_ideogram46_comfy_files():
    """ideogram_4.6_int8_convrot / _bf16 (Ideogram-4.6-dev-Comfy), as their headers read: Ideogram 4's keys plus the
    reference inputs, and in the INT8 file ComfyUI's attention config next to every block."""
    header = dict(HEADERS["ideogram4_int8_convrot.safetensors"])
    header["ref_latent_proj.weight"] = {"dtype": "BF16", "shape": [4608, 512]}
    header["ref_latent_proj.bias"] = {"dtype": "BF16", "shape": [4608]}
    header["reference_latent_indicator.weight"] = {"dtype": "BF16", "shape": [2, 4608]}
    for i in range(34):
        header[f"layers.{i}.attention.comfy_attention.config"] = {"dtype": "U8", "shape": [37]}
    assert detect.kind_of_header(header) == detect.IDEOGRAM_46
    config = detect.detect(header)
    assert config["ref_in_channels"] == 512 and config["stacked_qkv"] and config["num_layers"] == 34
    state = {k: torch.empty(v["shape"], device="meta") for k, v in header.items() if "comfy_attention" in k}
    state["layers.0.attention.qkv.weight"] = torch.empty(13824, 4608, device="meta")
    checkpoints.to_native_layout(state)
    assert not any("comfy_attention" in k for k in state)


def test_caption_cut_by_prompt_comments_is_taken_as_written():
    written = '{"style_description":{"color_palette":["#F2E3C6","#1F5F8B"]},"compositional_deconstruction":{"background":"sea","elements":[]}}'
    cut = written[:written.index("#")].rstrip()  # Forge's comments: from "#" to the end of the (only) line
    assert caption.recover_from_comments(written, cut) == written
    stripped = cut.replace("{", "").replace("}", "")  # sd-dynamic-prompts takes the braces too
    assert caption.recover_from_comments(written, stripped) == written
    # anything else done to the prompt (a wildcard) is left as it came, and plain prompts are never touched
    assert caption.recover_from_comments(written, cut + " extra") == cut + " extra"
    assert caption.recover_from_comments("a cat # note", "a cat") == "a cat"


def test_the_unconditional_model_is_found_behind_a_linked_folder(tmp_path, monkeypatch):
    # model folders are often links to another drive; Forge follows them when it lists checkpoints
    import os

    from forge_ideogram.native import settings

    real, models = tmp_path / "drive", tmp_path / "Stable-diffusion"
    real.mkdir()
    models.mkdir()
    (real / "ideogram4_unconditional_int8_convrot.safetensors").write_bytes(b"")
    try:
        os.symlink(real, models / "linked", target_is_directory=True)
    except OSError:
        pytest.skip("this system does not let the test make a link")
    monkeypatch.setattr(settings, "_folders", lambda: [("model", str(models))])
    monkeypatch.setitem(settings._files_cache, "time", -1e9)
    found = [os.path.basename(path) for _, path in settings.unconditional_files()]
    monkeypatch.setitem(settings._files_cache, "time", -1e9)
    assert found == ["ideogram4_unconditional_int8_convrot.safetensors"]


def test_an_edits_noise_is_shuffled_by_its_pictures():
    from forge_ideogram.native.edit_noise import pictures_key, shuffle

    noise = torch.randn(2, 128, 24, 40)
    first, second = torch.randn(1, 128, 10, 12), torch.randn(1, 128, 10, 12)
    key = pictures_key([first], 64.0)
    shuffled = shuffle(noise, key)
    assert shuffled.shape == noise.shape and abs(float((shuffled * noise).mean())) < 0.03
    assert torch.allclose(shuffled.sum(1).flatten(1).sort().values, noise.sum(1).flatten(1).sort().values)
    # reproducible with the same pictures, another order with others, untouched without any
    assert torch.equal(shuffled, shuffle(noise, pictures_key([first.clone()], 64.0)))
    assert len({key, pictures_key([second], 64.0), pictures_key([first, second], 64.0)}) == 3
    assert pictures_key([]) == 0 and shuffle(noise, 0) is noise
