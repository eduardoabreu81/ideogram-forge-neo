"""Magic Prompt's generation loop on a tiny causal model with Forge's key/value cache semantics: greedy decoding with
the cache equals decoding by recomputing the whole sequence, and the prompts are the LoRA's."""

import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_ideogram.native import magic_prompt as M  # noqa: E402

DIM, HEADS, LAYERS, VOCAB = 16, 2, 2, 40


def rope_freqs(head_dim, ids, theta, rope_scale=None, rope_dims=None, interleaved_mrope=False, device=None):
    """A stand-in for Forge's precompute_freqs_cis: positions (1, L) -> (L, head_dim) angles."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    return ids[0].float()[:, None] * inv[None]


def rotate(x, angles):
    a = torch.cat([angles, angles], dim=-1)
    half = x.shape[-1] // 2
    return x * a.cos() + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * a.sin()


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(DIM, 3 * DIM, bias=False)

    def forward(self, x, mask, angles, past):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, HEADS, -1).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, angles), rotate(k, angles)
        present = None
        if past is not None:  # Forge's Attention, verbatim logic
            index = 0
            if len(past) > 0:
                pk, pv, index = past
                if pk.shape[2] >= index + n:
                    pk[:, :, index:index + n] = k
                    pv[:, :, index:index + n] = v
                    k, v = pk[:, :, :index + n], pv[:, :, :index + n]
                    present = (pk, pv, index + n)
                else:
                    k = torch.cat((pk[:, :, :index], k), dim=2)
                    v = torch.cat((pv[:, :, :index], v), dim=2)
                    present = (k, v, index + n)
            else:
                present = (k, v, index + n)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out.transpose(1, 2).reshape(b, n, DIM), present


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.mlp = torch.nn.Linear(DIM, DIM)

    def forward(self, x, attention_mask=None, freqs_cis=None, optimized_attention=None, past_key_value=None):
        y, cache = self.attn(x, attention_mask, freqs_cis, past_key_value)
        x = x + y
        return x + torch.tanh(self.mlp(x)), cache


class Tokenizer:
    """Characters as tokens 0..30; decode joins them."""

    def tokenize_with_weights(self, text, disable_weights=True):
        return [[(min(ord(c) % 30, 29), 1.0) for c in text]]

    def __init__(self):
        self.tokenizer = types.SimpleNamespace(decode=lambda ids, skip_special_tokens=True: ",".join(map(str, ids)))


def model():
    torch.manual_seed(0)
    llama = torch.nn.Module()
    llama.layers = torch.nn.ModuleList([Layer() for _ in range(LAYERS)])
    llama.norm = torch.nn.LayerNorm(DIM)
    llama.lm_head = torch.nn.Linear(DIM, VOCAB)
    llama.embed_tokens = torch.nn.Embedding(VOCAB, DIM)
    llama.config = types.SimpleNamespace(head_dim=DIM // HEADS, rope_theta=10000.0, rope_scale=None, rope_dims=None)
    qwen = torch.nn.Module()
    qwen.model = llama
    qwen.get_input_embeddings = lambda: llama.embed_tokens
    qwen.build_image_inputs = lambda embeds, info: (None, None, None)
    clip = types.SimpleNamespace(transformer=qwen)
    clip.process_tokens = lambda tokens, device: (llama.embed_tokens(torch.tensor(tokens)), None, None, [])
    return clip


def full_greedy(clip, prompt_ids, steps):
    llama = clip.transformer.model
    ids = list(prompt_ids)
    out = []
    for _ in range(steps):
        x = llama.embed_tokens(torch.tensor([ids]))
        n = len(ids)
        mask = torch.full((n, n), torch.finfo(x.dtype).min / 4).triu_(1)
        angles = rope_freqs(DIM // HEADS, torch.arange(n)[None], 10000.0)
        for layer in llama.layers:
            x, _ = layer(x, mask, angles, None)
        token = int(llama.lm_head(llama.norm(x[:, -1]))[0].argmax())
        if token in (M.IM_END, M.END_OF_TEXT):
            break
        out.append(token)
        ids.append(token)
    return out


def test_cached_generation_equals_full_recompute(monkeypatch):
    backend = types.ModuleType("backend")
    attention = types.ModuleType("backend.attention")
    attention.attention_function = None
    llm = types.ModuleType("backend.nn.llm.llama")
    llm.precompute_freqs_cis = rope_freqs
    for name, mod in {"backend": backend, "backend.attention": attention, "backend.nn": types.ModuleType("backend.nn"),
                      "backend.nn.llm": types.ModuleType("backend.nn.llm"), "backend.nn.llm.llama": llm}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    clip, tokenizer = model(), Tokenizer()
    text = "a red fox"
    with torch.no_grad():
        reply = M.generate(clip, tokenizer, text, (), max_tokens=12, temperature=0.0, seed=0)
        expected = full_greedy(clip, [t for t, _ in tokenizer.tokenize_with_weights(text)[0]], 12)
    assert reply == ",".join(map(str, expected))
    # sampling is seeded
    with torch.no_grad():
        a = M.generate(clip, tokenizer, text, (), max_tokens=8, temperature=0.7, seed=5)
        b = M.generate(clip, tokenizer, text, (), max_tokens=8, temperature=0.7, seed=5)
    assert a == b


def test_prompts_and_ratios_follow_the_lora():
    assert M.aspect_ratio(1024, 768) == "4:3"
    assert M.aspect_ratio(7000, 1000) == "6:1"
    assert M.aspect_ratio(100, 900) == "1:6"
    text = M.chat("SYSTEM", "USER", images=2)
    assert text == ("<|im_start|>system\nSYSTEM<|im_end|>\n<|im_start|>user\n" + M.VISION_BLOCK * 2
                    + "USER<|im_end|>\n<|im_start|>assistant\n")
    assert M.EDIT.startswith("You are an image editing instruction assistant.")
    assert "v4 JSON composer" in M.T2I_CAPTION and "structured image-generation briefs" in M.T2I_BRIEF


def test_training_reference_shrinks_like_training():
    from PIL import Image

    out = M.training_reference(Image.new("RGB", (2048, 1024), (200, 10, 10)))
    assert out.shape == (1, 512, 1024, 3) and out.max() <= 1.0
    small = M.training_reference(Image.new("RGB", (300, 200)))
    assert small.shape == (1, 200, 300, 3)


def test_ideograms_lora_keys_reach_forges_qwen3vl_modules():
    """The key patterns of qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors (read from its header), against
    the module names of Forge's Qwen3VL (backend/nn/llm/llama.py and qwen35.py)."""
    from forge_ideogram.native import lora_delta

    prefix = "text_encoders.transformer."
    layers = [f"model.layers.{i}.{p}" for i in (0, 35) for p in ("self_attn.q_proj", "self_attn.k_proj",
                                                                  "self_attn.v_proj", "self_attn.o_proj",
                                                                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    layers += [f"visual.blocks.{i}.{p}" for i in (0, 26) for p in ("attn.qkv", "attn.proj", "mlp.linear_fc1",
                                                                  "mlp.linear_fc2")]
    layers += ["visual.merger.linear_fc1", "visual.merger.linear_fc2", "visual.deepstack_merger_list.2.linear_fc1"]
    tensors = {}
    for layer in layers:
        tensors[f"{prefix}{layer}.lora_A.weight"] = torch.zeros(128, 8)
        tensors[f"{prefix}{layer}.lora_B.weight"] = torch.zeros(8, 128)
        tensors[f"{prefix}{layer}.alpha"] = torch.tensor(64.0)
    delta = lora_delta.LoraDelta(tensors, 1.0, M.TE_PREFIXES, M.TE_RENAMES)
    assert set(delta.pairs) == set(layers)
    assert delta.pairs["model.layers.0.self_attn.q_proj"][2] == 0.5  # alpha / rank
    # transformers' names reach the same modules
    assert lora_delta.layer_name("base_model.model.model.language_model.layers.3.mlp.up_proj", M.TE_PREFIXES,
                                 M.TE_RENAMES) == "model.layers.3.mlp.up_proj"


def test_lora_found_in_the_folders_forge_adds(tmp_path, monkeypatch):
    """--forge-ref-a1111-home, --forge-ref-comfy-home and extra_model_paths.yaml add their folders to --lora-dirs and
    --text-encoder-dirs (lists): the LoRA is found there, as in Forge's own folders (issue #1)."""
    models, a1111, comfy = tmp_path / "models", tmp_path / "a1111" / "models" / "Lora", tmp_path / "comfy" / "text_encoders"
    for folder in (models / "Lora", a1111, comfy):
        folder.mkdir(parents=True)
    (a1111 / "ideogram46_magic_prompt_bf16.safetensors").write_bytes(b"")
    (comfy / "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors").write_bytes(b"")
    (a1111 / "some_style.safetensors").write_bytes(b"")
    package = types.ModuleType("modules")
    paths = types.SimpleNamespace(models_path=str(models))
    shared = types.SimpleNamespace(cmd_opts=types.SimpleNamespace(lora_dir=None, lora_dirs=[str(a1111)],
                                                                  text_encoder_dirs=[str(comfy)]))
    package.paths, package.shared = paths, shared
    monkeypatch.setitem(sys.modules, "modules", package)
    monkeypatch.setitem(sys.modules, "modules.paths", paths)
    monkeypatch.setitem(sys.modules, "modules.shared", shared)
    names = sorted(Path(p).name for p in M.lora_files())
    assert names == ["ideogram46_magic_prompt_bf16.safetensors", "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"]
