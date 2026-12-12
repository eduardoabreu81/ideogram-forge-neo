"""Magic Prompt's generation loop on a tiny causal model with Forge's key/value cache semantics: greedy decoding with
the cache equals decoding by recomputing the whole sequence, and the prompts are the LoRA's."""

import contextlib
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


def _writing_setup(monkeypatch):
    """A fake Forge (memory_management) and Ideogram engine for magic_prompt.writing: records what Forge would see of
    the text encoder when it loads it, and the unloads."""
    seen, events = [], []

    class Loaded:
        def __init__(self, model):
            self.model = model

        def model_unload(self):
            events.append("unload")

    mm = types.ModuleType("backend.memory_management")
    mm.current_loaded_models = []
    mm.soft_empty_cache = lambda: None

    def load_model_gpu(patcher):
        seen.append({name for name, _ in patcher.model.named_parameters()})
        mm.current_loaded_models.insert(0, Loaded(patcher))
        events.append("load")

    mm.load_model_gpu = load_model_gpu
    backend = types.ModuleType("backend")
    backend.memory_management = mm
    monkeypatch.setitem(sys.modules, "backend", backend)
    monkeypatch.setitem(sys.modules, "backend.memory_management", mm)

    qwen = torch.nn.Module()
    qwen.model = torch.nn.Module()
    qwen.model.embed_tokens = torch.nn.Embedding(10, 4)
    qwen.model.layer = torch.nn.Linear(4, 4)
    qwen.visual = torch.nn.Linear(4, 4)
    qwen.get_input_embeddings = lambda: qwen.model.embed_tokens
    patcher = types.SimpleNamespace(model=qwen, patches={}, load_device=torch.device("cpu"))
    text_engine = types.SimpleNamespace(text_encoder=types.SimpleNamespace(transformer=qwen), tokenizer=None)
    engine = types.SimpleNamespace(forge_objects=types.SimpleNamespace(clip=types.SimpleNamespace(patcher=patcher)),
                                   text_engine_ideogram=text_engine)

    class Delta:
        @contextlib.contextmanager
        def applied(self, module, release=False):
            events.append(("lora", release))
            yield types.SimpleNamespace(handles=[None] * M.MIN_LANGUAGE_LAYERS)

    monkeypatch.setattr(M, "lora", lambda path=None: Delta())
    return engine, qwen, patcher, seen, events


def test_writing_leaves_the_table_and_the_vision_tower_in_ram(monkeypatch):
    """Forge puts the biggest modules on the GPU first: the 1.19 GB embedding table, read one row per token, and the
    vision tower without pictures, are hidden from it while Magic Prompt writes, so their room goes to the layers;
    everything is put back, off the GPU, when the block ends (issue #1)."""
    engine, qwen, patcher, seen, events = _writing_setup(monkeypatch)
    embedding, visual = qwen.model.embed_tokens, qwen.visual
    mm = sys.modules["backend.memory_management"]
    mm.current_loaded_models.append(types.SimpleNamespace(model=patcher, model_unload=lambda: events.append("unload")))
    with M.writing(engine, pictures=False) as text_engine:
        assert text_engine is engine.text_engine_ideogram
        assert seen[-1] == {"model.layer.weight", "model.layer.bias"}
        ids = torch.tensor([[3, 7]])
        assert torch.equal(qwen.get_input_embeddings()(ids), embedding(ids))
        assert qwen.get_input_embeddings().compute_device == torch.device("cpu")
    assert events == ["unload", "load", ("lora", True), "unload"]
    assert qwen.model.embed_tokens is embedding and qwen.visual is visual
    assert not mm.current_loaded_models

    # with pictures the vision tower is needed; an error still puts everything back
    try:
        with M.writing(engine, pictures=True):
            assert seen[-1] == {"model.layer.weight", "model.layer.bias", "visual.weight", "visual.bias"}
            raise ValueError("no JSON")
    except ValueError:
        pass
    assert qwen.model.embed_tokens is embedding and qwen.visual is visual


def test_writing_keeps_a_patched_table_where_forge_puts_it(monkeypatch):
    """A LoRA Forge merges into the table or the vision tower (from the prompt): nothing is hidden or unloaded."""
    engine, _, patcher, seen, events = _writing_setup(monkeypatch)
    patcher.patches = {"transformer.model.embed_tokens.weight": []}
    with M.writing(engine, pictures=False):
        assert "model.embed_tokens.weight" in seen[-1] and "visual.weight" in seen[-1]
    assert events == ["load", ("lora", True)]


def test_magic_prompt_lora_leaves_the_gpu_when_done():
    """Magic Prompt's LoRA (0.84 GB) left on the GPU after a run took that VRAM from the text encoder's next load and
    from the models (issue #1: 1 GB less usable on the second text-to-image turn); the unconditional LoRA, applied at
    every step, keeps its copies."""
    from forge_ideogram.native import lora_delta

    module = torch.nn.Module()
    module.proj = torch.nn.Linear(4, 4)
    delta = lora_delta.LoraDelta({"proj.lora_A.weight": torch.ones(2, 4), "proj.lora_B.weight": torch.ones(4, 2)},
                                 1.0, (), ())
    x = torch.ones(1, 4)
    plain = module.proj(x)
    with delta.applied(module, release=True):
        assert not torch.equal(module.proj(x), plain)
        assert delta._device_cache
    assert not delta._device_cache
    assert torch.equal(module.proj(x), plain)
    with delta.applied(module):
        module.proj(x)
    assert delta._device_cache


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


def _lora_keys():
    import gzip
    import json

    with gzip.open(Path(__file__).parent / "fixtures" / "magic_prompt_lora_keys.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def test_the_magic_prompt_lora_reaches_qwen3vl_language_layers():
    """The header of the public copy of Ideogram's LoRA (ideogram46_magic_prompt_bf16): 368 layers, the 252 of the
    language model among them; a Stable Diffusion LoRA reaches none."""
    keys = _lora_keys()
    assert len(M.lora_layers(keys)) == 368
    assert M.language_layers(keys) == 252
    sd = ["lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
          "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_up.weight",
          "lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight",
          "lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight"]
    assert M.language_layers(sd) == 0


def test_another_models_magic_prompt_file_is_passed_over(tmp_path):
    """A file named magic_prompt that is not Ideogram's LoRA (issue #1: v0.2.1 looked in more folders and could take
    it, being first in path order) is skipped; the known names come first, then the others, in path order."""
    real = _lora_keys()
    sd = ["lora_unet_x.lora_down.weight", "lora_unet_x.lora_up.weight"]
    files = {"a_sdxl_magic_prompt_style.safetensors": sd,
             "b_my_magic_prompt_copy.safetensors": real,
             "z_ideogram46_magic_prompt_bf16.safetensors": real}
    for name in files:
        (tmp_path / name).write_bytes(b"")
    paths = [str(tmp_path / name) for name in files]
    keys_of = lambda path: files[Path(path).name]  # noqa: E731
    M._checked.clear()
    picked, skipped = M.pick_lora(paths, keys_of)
    assert Path(picked).name == "z_ideogram46_magic_prompt_bf16.safetensors"
    assert skipped == []
    picked, skipped = M.pick_lora(paths[:2], keys_of)
    assert Path(picked).name == "b_my_magic_prompt_copy.safetensors"
    assert [Path(p).name for p in skipped] == ["a_sdxl_magic_prompt_style.safetensors"]
    assert M.pick_lora(paths[:1], keys_of) == (None, paths[:1])
