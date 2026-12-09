"""The DiT against Ideogram's own transformers (tests/reference), on small random models, in float32."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_ideogram.native import transformer as T  # noqa: E402
from tests.reference import ideogram4_official as R4  # noqa: E402
from tests.reference import ideogram46_official as R46  # noqa: E402

HEADS, HEAD_DIM, LAYERS, FFN, ADALN, TEXT = 2, 16, 2, 40, 12, 24
SECTION = (4, 2, 2)  # sums to HEAD_DIM / 2


def small(ref_in=0):
    torch.manual_seed(0)
    dit = T.IdeogramDiT(in_channels=128, num_layers=LAYERS, num_attention_heads=HEADS, attention_head_dim=HEAD_DIM,
                        intermediate_size=FFN, adaln_dim=ADALN, llm_features_dim=TEXT, rope_theta=5000000,
                        mrope_section=SECTION, ref_in_channels=ref_in)
    with torch.no_grad():
        for p in dit.parameters():
            p.copy_(torch.randn_like(p) * 0.2)
    return dit.eval()


def official(dit, version):
    module = R46 if version == "4.6" else R4
    config_cls = module.Ideogram4_6Config if version == "4.6" else module.Ideogram4Config
    model_cls = module.Ideogram4_6Transformer if version == "4.6" else module.Ideogram4Transformer
    config = config_cls(emb_dim=HEADS * HEAD_DIM, num_layers=LAYERS, num_heads=HEADS, intermediate_size=FFN,
                        adanln_dim=ADALN, in_channels=128, llm_features_dim=TEXT, mrope_section=SECTION)
    ref = model_cls(config).eval()
    missing, unexpected = ref.load_state_dict(dit.state_dict(), strict=False)
    assert not unexpected and all("inv_freq" in m for m in missing), (missing, unexpected)
    return ref


def packed(dit, x, context, refs, version):
    """The official model's inputs for the sequence [text, references, picture] of one sample."""
    gh, gw = x.shape[-2:]
    text_len = context.shape[1]
    if refs and version == "4.6":
        context = context[:, :-T.GENERATION_TOKENS]
        text_len = context.shape[1]
    ref_tokens, grids = [], []
    for ref in refs:
        tokens, rh, rw = T.to_reference_tokens(ref)
        ref_tokens.append(tokens)
        grids.append((rh, rw))
    n_ref = sum(t.shape[1] for t in ref_tokens)
    n_img = gh * gw
    L = text_len + n_ref + n_img
    llm = torch.zeros(1, L, TEXT)
    llm[:, :text_len] = context
    z = torch.zeros(1, L, 128)
    z[:, text_len + n_ref:] = T.to_tokens(x)
    refl = torch.zeros(1, L, 512)
    if n_ref:
        refl[:, text_len:text_len + n_ref] = torch.cat(ref_tokens, dim=1)
    indicator = torch.zeros(1, L, dtype=torch.long)
    indicator[:, :text_len] = R46.LLM_TOKEN_INDICATOR
    indicator[:, text_len:text_len + n_ref] = R46.INPUT_IMAGE_LATENT_INDICATOR
    indicator[:, text_len + n_ref:] = R46.OUTPUT_IMAGE_INDICATOR
    positions = T.position_ids(text_len, gh, gw, "cpu", grids)[None]
    inputs = dict(llm_features=llm, x=z, position_ids=positions, segment_ids=torch.ones(1, L, dtype=torch.long),
                  indicator=indicator)
    if version == "4.6":
        inputs["ref_latents"] = refl
    return inputs, text_len + n_ref


@pytest.mark.parametrize("version", ["4", "4.6"])
@pytest.mark.parametrize("with_refs", [False, True])
def test_matches_official(version, with_refs):
    if version == "4" and with_refs:
        pytest.skip("Ideogram 4 has no references")
    dit = small(512 if version == "4.6" else 0)
    ref = official(dit, version)
    torch.manual_seed(1)
    x = torch.randn(1, 128, 3, 4)
    context = torch.randn(1, 7, TEXT) * 50  # Qwen3-VL's states are large
    refs = [torch.randn(1, 128, 4, 6), torch.randn(1, 128, 2, 2)] if with_refs else []
    sigma = torch.tensor([0.7])
    ours = dit.compute(x, sigma, context, {}, ref_latents=refs)
    inputs, start = packed(dit, x, context, refs, version)
    with torch.no_grad():
        theirs = ref(t=1.0 - sigma, **inputs)[:, start:]
    expected = -T.to_latent(theirs, 3, 4)
    torch.testing.assert_close(ours, expected, rtol=2e-4, atol=2e-4)


def test_image_only_matches_official_unconditional_pass():
    """Ideogram 4's negative branch: the picture's tokens alone (pipeline_ideogram4.py)."""
    dit = small()
    ref = official(dit, "4")
    torch.manual_seed(2)
    x = torch.randn(1, 128, 3, 3)
    sigma = torch.tensor([0.4])
    ours = dit.compute(x, sigma, None, {}, image_only=True)
    n = 9
    positions = T.position_ids(0, 3, 3, "cpu")[None]
    with torch.no_grad():
        theirs = ref(llm_features=torch.zeros(1, n, TEXT), x=T.to_tokens(x), t=1.0 - sigma, position_ids=positions,
                     segment_ids=torch.ones(1, n, dtype=torch.long),
                     indicator=torch.full((1, n), R4.OUTPUT_IMAGE_INDICATOR))
    torch.testing.assert_close(ours, -T.to_latent(theirs, 3, 3), rtol=2e-4, atol=2e-4)


def test_float16_path_is_exact_up_to_rounding():
    """Under float16 the residual stays float32 and branches run scaled; the result matches float32 closely and has no
    overflow even with large text features."""
    dit = small(512)
    torch.manual_seed(3)
    x = torch.randn(1, 128, 4, 4)
    context = torch.randn(1, 6, TEXT) * 1e4
    refs = [torch.randn(1, 128, 4, 4)]
    sigma = torch.tensor([0.5])
    full = dit.compute(x, sigma, context, {}, ref_latents=refs)
    half = dit.half()
    out = half.compute(x.half(), sigma, context.half(), {}, ref_latents=[r.half() for r in refs])
    assert torch.isfinite(out).all()
    assert (out.float() - full).abs().max() < 0.05 * full.abs().max()


def test_reference_tokens_match_the_pipelines_packing():
    """A reference token is a 4 x 4 patch of the autoencoder's 32-channel latent, (row, column, channel)
    (pipeline_ideogram4_6._encode_reference_image), here built from Forge's patchified latent."""
    torch.manual_seed(4)
    raw = torch.randn(1, 32, 8, 12)  # the autoencoder's latent, /8
    patchified = raw.reshape(1, 32, 4, 2, 6, 2).permute(0, 1, 3, 5, 2, 4).reshape(1, 128, 4, 6)  # FLUX.2's /16
    ours, gh, gw = T.to_reference_tokens(patchified)
    official = raw.view(1, 32, 2, 4, 3, 4).permute(0, 2, 4, 3, 5, 1).reshape(1, 6, 512)
    assert (gh, gw) == (2, 3)
    torch.testing.assert_close(ours, official)


def test_reference_positions_match_the_pipeline():
    grids = [(4, 6), (3, 2), (5, 5)]
    ours = T.position_ids(10, 1, 1, "cpu", grids)[10:-1]
    blocks, next_start = [], 0
    for gh, gw in grids:  # pipeline_ideogram4_6._reference_position_ids
        offset = next_start + 1
        h = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
        w = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(h), h, w], dim=1) + offset)
        next_start = offset + max(gh, gw)
    official = torch.cat(blocks)
    official = official - int(official.min()) + 10
    assert torch.equal(ours, official)
