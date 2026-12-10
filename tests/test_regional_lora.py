"""Regional LoRA on a tiny DiT: the hooks take a LoRA away exactly where its weight is 0 and leave it where it is 1,
in every layer that sees tokens (the input projections and the final layer included), and the weights line up with
[text | references | picture] and with Ideogram 4's image-only pass."""

import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_ideogram.native import caption, regional, regional_lora  # noqa: E402
from forge_ideogram.native import transformer as T  # noqa: E402

TEXT = 12


def tiny(ref_in=0):
    torch.manual_seed(0)
    dit = T.IdeogramDiT(num_layers=2, num_attention_heads=2, attention_head_dim=16, intermediate_size=24, adaln_dim=8,
                        llm_features_dim=TEXT, mrope_section=(4, 2, 2), ref_in_channels=ref_in)
    with torch.no_grad():
        for p in dit.parameters():
            p.copy_(torch.randn_like(p) * 0.2)
    return dit.eval()


LAYERS = ("llm_cond_proj", "input_proj", "layers.0.attention.qkv", "layers.1.feed_forward.w2", "final_layer.linear",
          "layers.0.adaln_modulation")


def lowranks(dit, rank=3):
    torch.manual_seed(1)
    out = {}
    for path in LAYERS:
        m = dit.get_submodule(path)
        out[path] = regional.LowRank(torch.randn(m.out_features, rank) * 0.2, torch.randn(rank, m.in_features) * 0.2, 1.0)
    return out


def merged(dit, layers):
    other = tiny(512 if dit.has_references else 0)
    with torch.no_grad():
        for path, lr in layers.items():
            other.get_submodule(path).weight += (lr.up @ lr.down) * lr.scale
    return other


def activate(dit, layers, layout):
    regional_lora.patch(dit, [regional_lora.Spec("style", [0], 1.0, layers)], {layout_len(layout): layout})


def layout_len(layout):
    return layout._count


def make_layout(count, tokens, box=(0.0, 0.0, 1.0, 1.0)):
    layout = regional_lora.Layout([box], [tokens], [[regional.Mention("style", 1.0)]])
    layout._count = count
    return layout


def test_weight_one_everywhere_is_the_lora_merged():
    """Every text token and the whole picture inside the box: the model behaves as with the LoRA merged, except where
    it cannot be localized (the time modulation keeps it whole anyway)."""
    base = tiny()
    with_lora = merged(base, lowranks(base))
    torch.manual_seed(2)
    x, sigma, context = torch.randn(1, 128, 2, 3), torch.tensor([0.5]), torch.randn(1, 5, TEXT)
    expected = with_lora.compute(x, sigma, context, {})
    # the merged model with the regional hooks: weight 1 everywhere takes nothing away
    activate(with_lora, lowranks(base), make_layout(5, list(range(5))))
    try:
        out = with_lora.compute(x, sigma, context, {})
    finally:
        regional_lora.release()
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_weight_zero_outside_takes_the_lora_away():
    """No text token of the element and a box that misses most of the picture: at the layer level the LoRA is gone
    outside. Checked on input_proj's output token by token."""
    base = tiny()
    layers = lowranks(base)
    with_lora = merged(base, layers)
    activate(with_lora, layers, make_layout(4, [], box=(0.0, 0.0, 0.5, 0.5)))  # top-left cell of a 2 x 2 grid
    seen = {}
    handle = with_lora.input_proj.register_forward_hook(lambda m, i, o: seen.setdefault("out", o.detach().clone()))
    try:
        torch.manual_seed(3)
        x = torch.randn(1, 128, 2, 2)
        with_lora.compute(x, torch.tensor([0.4]), torch.randn(1, 4, TEXT), {})
    finally:
        handle.remove()
        regional_lora.release()
    tokens = T.to_tokens(x)
    plain = base.input_proj(tokens)
    full = with_lora.input_proj(tokens)
    # hooks registered after ours see our output: token 0 keeps the LoRA, tokens 1..3 lose it
    torch.testing.assert_close(seen["out"][:, 0], full[:, 0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(seen["out"][:, 1:], plain[:, 1:], rtol=1e-5, atol=1e-6)


def test_unconditional_model_takes_the_loras():
    """Ideogram 4's unconditional model gets the prompt's LoRAs as hooks: a global one acts as if merged, and a regional
    one whose box covers the picture too (its image-only pass has no text)."""
    base = tiny()
    layers = lowranks(base)
    torch.manual_seed(4)
    x, sigma = torch.randn(1, 128, 2, 3), torch.tensor([0.5])
    expected = merged(base, layers).compute(x, sigma, None, {}, image_only=True)
    options = {"cond_or_uncond": [regional_lora.UNCOND]}
    regional_lora.hook_unconditional(base, {path: [(-1, lr)] for path, lr in layers.items()})
    try:
        out = base.compute(x, sigma, None, options, image_only=True)
    finally:
        regional_lora.release()
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    other = tiny()
    activate(other, layers, make_layout(5, [0]))  # the conditional model's regional state (another DiT here)
    regional_lora.state.dit = tiny()
    regional_lora.hook_unconditional(base, {path: [(0, lr)] for path, lr in layers.items()})
    try:
        out = base.compute(x, sigma, None, options, image_only=True)
    finally:
        regional_lora.release()
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_weights_follow_the_sequence_with_references_and_image_only():
    dit = tiny(512)
    layout = make_layout(9, [1, 2], box=(0.0, 0.5, 1.0, 1.0))
    activate(dit, lowranks(dit), layout)
    try:
        refs = [torch.zeros(1, 128, 4, 2)]  # 2 x 1 reference tokens
        # with references the prompt loses its 3-token header: 6 text tokens, found under the caption's 9
        assert regional_lora.begin(dit, (6, 2, 2, ((2, 1),)), 1, {}, "cpu", torch.float32)
        w = regional_lora.state.weights
        assert w.shape == (1, 1, 6 + 2 + 4)
        assert w[0, 0, :6].tolist() == [0, 1, 1, 0, 0, 0]
        assert w[0, 0, 6:8].tolist() == [0, 0]  # references never take a regional LoRA
        assert w[0, 0, 8:].tolist() == [0, 1, 0, 1]  # the right half of the 2 x 2 picture
        regional_lora.end()
        # Ideogram 4's unconditional pass: the picture alone
        assert regional_lora.begin(dit, (0, 2, 2, ()), 2, {"cond_or_uncond": [1]}, "cpu", torch.float32)
        assert regional_lora.state.weights.shape == (1, 2, 4)
        regional_lora.end()
        # a real pass with references runs and matches the shapes everywhere
        out = dit.compute(torch.randn(1, 128, 2, 2), torch.tensor([0.5]), torch.randn(1, 9, TEXT), {}, ref_latents=refs)
        assert out.shape == (1, 128, 2, 2) and torch.isfinite(out).all()
    finally:
        regional_lora.release()
    assert regional_lora.state.dit is None and not regional_lora.state.handles


class FastTokenizer:
    """One token per character, with offsets, and the same ids as the slow side."""

    is_fast = True

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_element_tokens_are_found_in_the_prepared_caption(monkeypatch):
    from forge_ideogram.native import template as text_engine

    fast = FastTokenizer()
    engine = types.SimpleNamespace(prepare=caption.prepare, tokenizer=types.SimpleNamespace(tokenizer=fast),
                                   token_ids=lambda line: fast.encode(text_engine.chat(caption.prepare(line))))
    prompt = ('{ "compositional_deconstruction": {"elements": [{"desc": "a cat <lora:cat:0.8>", "type": "obj", '
              '"bbox": [0, 0, 500, 500]}, {"type": "text", "text": "HI", "desc": "title"}], "background": "white"},'
              ' "high_level_description": "a cat under a title <lora:global:1>"}')
    layouts, global_names = regional_lora.collect(engine, [prompt])
    assert global_names == {"global"}
    (count, layout), = layouts.items()
    text = text_engine.chat(caption.prepare(regional.strip_networks(prompt)))
    assert count == len(text)
    first = "".join(text[t] for t in layout.element_tokens[0])
    assert first == '{"type":"obj","bbox":[0,0,500,500],"desc":"a cat "}'
    assert "".join(text[t] for t in layout.element_tokens[1]) == '{"type":"text","text":"HI","desc":"title"}'
    assert layout.boxes == [(0.0, 0.0, 0.5, 0.5), None]
    assert [m.name for m in layout.loras[0]] == ["cat"] and layout.loras[1] == []
