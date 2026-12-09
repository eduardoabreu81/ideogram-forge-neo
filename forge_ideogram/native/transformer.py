# Ideogram for Forge Neo
# The Ideogram 4 / 4.6 DiT, ported from Ideogram's inference code (modeling_ideogram4.py and modeling_ideogram4_6.py,
# Apache-2.0; native/__init__.py has the sources).
#
# One sequence runs through 34 single-stream blocks: the prompt's tokens (13 hidden layers of Qwen3-VL 8B side by
# side, 53248 values, through an RMS norm and one projection), for Ideogram 4.6 the reference pictures' tokens (4 x 4
# latent patches, 512 values) and the tokens of the picture being made (2 x 2 latent patches, 128 values). A block is
# attention and a SwiGLU MLP, each between two RMS norms (the second normalizes the branch's output, a "sandwich"),
# under a scale and a tanh gate from the time embedding. Positions are Qwen3-VL's interleaved three-axis rotary
# embedding: text token i at (i, i, i), a reference grid right after the text as Qwen-VL places pictures, the picture
# being made at (0, row, column) + 65536.
#
# Ideogram 4's guidance runs a second, unconditional model on the picture's tokens alone. That pass is this same
# forward with no text (image_only): guidance.py decides which rows of a batch take it, and with which weights.
#
# Numerics. Under bf16 or float32 the arithmetic is the reference's. Under float16 (RTX 20 and older, no bf16) the
# residual stream stays in float32 and every branch runs scaled down by 2^-8 before its output norm: v and w3's output
# are multiplied by the scale, the rest of each branch is linear in them, and the output norm is scale-invariant, so
# dividing back in float32 before the norm gives the same result while the branch never passes float16's 65504.
#
# Layers are plain torch modules: built inside Forge's using_forge_operations they become Forge operations (dtype,
# INT8 ConvRot, GGUF, offload, LoRA); outside it they stay torch modules for the CPU tests. Module names are the
# Comfy-Org files' (attention.qkv, attention.o); checkpoints.py brings other layouts to them where it can.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_DIM = 256
PATCH = 2
# a reference token is 2 x 2 of the patchified cells Forge hands over (4 x 4 of the autoencoder's own latent)
REF_GROUP = 2
IMAGE_POSITION_OFFSET = 65536
T_SCALE = 1e4
QK_EPS = 1e-5
TEXT_EPS = 1e-6
FINAL_EPS = 1e-6
# the prompt template ends with the assistant's header, "<|im_start|>assistant\n", three tokens. Ideogram 4.6 reads a
# prompt that comes with reference pictures without it; the text encoder is causal, so leaving out the last three rows
# is the prompt encoded without the header
GENERATION_TOKENS = 3
# float16: the scale every branch runs at (see the header)
HALF_SCALE = 2.0 ** -8


# --- layout helpers, shared with the engine and the tests


def to_tokens(x):
    """Latent (B, 128, H, W) in FLUX.2's patchified layout (channel, patch row, patch column) -> (B, H * W, 128) in the
    model's (patch row, patch column, channel)."""
    b, c, gh, gw = x.shape
    x = x.reshape(b, c // (PATCH * PATCH), PATCH, PATCH, gh, gw)
    return x.permute(0, 4, 5, 2, 3, 1).reshape(b, gh * gw, c)


def to_latent(tokens, gh, gw):
    b, _, c = tokens.shape
    x = tokens.reshape(b, gh, gw, PATCH, PATCH, c // (PATCH * PATCH))
    return x.permute(0, 5, 3, 4, 1, 2).reshape(b, c, gh, gw)


def to_reference_tokens(x):
    """Latent (B, 128, H, W) of a reference picture -> tokens (B, ceil(H/2) * ceil(W/2), 512) and the grid: a token is a
    4 x 4 patch of the autoencoder's latent, (patch row, patch column, channel). An odd side is padded by repetition
    (the engine hands over whole tokens, this only guards the shape)."""
    b, c, h, w = x.shape
    if h % REF_GROUP or w % REF_GROUP:
        x = F.pad(x, (0, w % REF_GROUP, 0, h % REF_GROUP), mode="replicate")
        h, w = x.shape[-2:]
    gh, gw = h // REF_GROUP, w // REF_GROUP
    x = x.reshape(b, c // (PATCH * PATCH), PATCH, PATCH, gh, REF_GROUP, gw, REF_GROUP)
    return x.permute(0, 4, 6, 5, 2, 7, 3, 1).reshape(b, gh * gw, c * REF_GROUP * REF_GROUP), gh, gw


def _grid(gh, gw, device):
    h = torch.arange(gh, device=device).repeat_interleave(gw)
    w = torch.arange(gw, device=device).repeat(gh)
    return torch.stack([torch.zeros_like(h), h, w], dim=1)


def reference_starts(text_len, grids):
    """Where each reference grid starts (on all three axes): the first right after the text, each next one past the
    longer side of the one before, plus one, as Qwen-VL places pictures after a text."""
    starts, start = [], text_len
    for rows, columns in grids:
        starts.append(start)
        start += max(rows, columns) + 1
    return starts


def position_ids(text_len, gh, gw, device, grids=()):
    """(L, 3) positions of the sequence [text, references, picture]."""
    parts = [torch.arange(text_len, device=device)[:, None].expand(text_len, 3)]
    parts += [_grid(rh, rw, device) + start for (rh, rw), start in zip(grids, reference_starts(text_len, grids))]
    parts.append(_grid(gh, gw, device) + IMAGE_POSITION_OFFSET)
    return torch.cat(parts)


def rope(ids, head_dim, theta, mrope_section):
    """ids (L, 3) -> (cos, sin), each (L, head_dim) float32: Qwen3-VL's interleaved MRoPE. Every frequency turns with
    the t position, except that among the first 3 * section[1] frequencies each second of three turns with h, and among
    the first 3 * section[2] each third of three with w; the halves are rotated as rotate_half does."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=ids.device) / head_dim))
    angles = ids.to(torch.float32).T[:, :, None] * inv_freq  # (3, L, head_dim / 2)
    out = angles[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        index = torch.arange(offset, mrope_section[axis] * 3, 3, device=ids.device)
        out[:, index] = angles[axis][:, index]
    emb = torch.cat([out, out], dim=-1)
    return emb.cos(), emb.sin()


_rope_cache = {}


def rope_table(text_len, gh, gw, head_dim, theta, mrope_section, device, grids=()):
    """The rotation of every token, kept for the one shape in use: every block of every step reads the same table."""
    key = (text_len, gh, gw, head_dim, theta, tuple(mrope_section), str(device), tuple(grids))
    if key not in _rope_cache:
        _rope_cache.clear()
        _rope_cache[key] = rope(position_ids(text_len, gh, gw, device, grids), head_dim, theta, mrope_section)
    return _rope_cache[key]


def apply_rope(x, cos, sin):
    """x (B, L, H, D) -> rotated in float32 and returned in x's dtype; cos, sin (L, D)."""
    y = x.float()
    half = y.shape[-1] // 2
    rotated = torch.cat([-y[..., half:], y[..., :half]], dim=-1)
    return (y * cos[:, None] + rotated * sin[:, None]).to(x.dtype)


def sinusoidal_embedding(t, dim):
    """t (B,) in [0, 1] -> (B, dim) float32: sines then cosines of t * 1e4 over log-spaced frequencies."""
    half = dim // 2
    step = math.log(T_SCALE) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -step)
    emb = (t.float() * T_SCALE)[..., None] * freq
    return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


def _norm(module, x):
    """An RMS norm module over x in float32 -> float32. A Forge operation casts its own weight (device, dtype, LoRA,
    offload) when it runs with manual cast; otherwise the weight is used as it is, in float32."""
    if getattr(module, "parameters_manual_cast", False):
        return module(x.float())
    weight = module.weight
    weight = None if weight is None else weight.to(device=x.device, dtype=torch.float32)
    return F.rms_norm(x.float(), module.normalized_shape, weight, module.eps)


def _attention(q, k, v, heads, transformer_options):
    """q, k, v (B, H, L, D) -> (B, L, H * D). Forge's attention (with its backends and the hooks extensions put on it)
    when Forge is there, torch's otherwise (CPU tests)."""
    try:
        from backend import attention as forge_attention
    except ImportError:
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)
    return forge_attention.attention_function(q, k, v, heads, skip_reshape=True,
                                              transformer_options=transformer_options or {})


class FeedForward(nn.Module):
    """SwiGLU, w2(silu(w1(x)) * w3(x)); a file with the two input projections stacked (w13, rows w1 then w3) runs
    them as one."""

    def __init__(self, dim, hidden_dim, stacked=False):
        super().__init__()
        self.stacked = stacked
        if stacked:
            self.w13 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        else:
            self.w1 = nn.Linear(dim, hidden_dim, bias=False)
            self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x, scale=1.0):
        """scale multiplies w3's output, so the result comes out multiplied by it (the float16 path)."""
        gate, up = self.w13(x).chunk(2, dim=-1) if self.stacked else (self.w1(x), self.w3(x))
        if scale != 1.0:
            up = up * scale
        return self.w2(F.silu(gate) * up)


class Attention(nn.Module):
    def __init__(self, dim, heads, stacked=True):
        super().__init__()
        self.heads = heads
        self.stacked = stacked
        if stacked:
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        else:
            self.to_q = nn.Linear(dim, dim, bias=False)
            self.to_k = nn.Linear(dim, dim, bias=False)
            self.to_v = nn.Linear(dim, dim, bias=False)
        self.norm_q = nn.RMSNorm(dim // heads, eps=QK_EPS)
        self.norm_k = nn.RMSNorm(dim // heads, eps=QK_EPS)
        self.o = nn.Linear(dim, dim, bias=False)

    def project(self, x):
        """x (B, L, D) -> q, k, v, each (B, L, H, D / H)."""
        b, n, _ = x.shape
        if self.stacked:
            return self.qkv(x).view(b, n, 3, self.heads, -1).unbind(2)
        return tuple(p(x).view(b, n, self.heads, -1) for p in (self.to_q, self.to_k, self.to_v))

    def forward(self, x, cos, sin, transformer_options=None, scale=1.0):
        """scale multiplies v, so the output comes out multiplied by it (the float16 path)."""
        q, k, v = self.project(x)
        if scale != 1.0:
            v = v * scale
        q = _norm(self.norm_q, q).to(v.dtype)
        k = _norm(self.norm_k, k).to(v.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = _attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), self.heads, transformer_options)
        return self.o(out)


class Block(nn.Module):
    def __init__(self, dim, heads, ffn_dim, adaln_dim, eps, stacked_qkv=True, stacked_ffn=False):
        super().__init__()
        self.attention = Attention(dim, heads, stacked_qkv)
        self.feed_forward = FeedForward(dim, ffn_dim, stacked_ffn)
        self.attention_norm1 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm1 = nn.RMSNorm(dim, eps=eps)
        self.attention_norm2 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm2 = nn.RMSNorm(dim, eps=eps)
        self.adaln_modulation = nn.Linear(adaln_dim, 4 * dim, bias=True)

    def forward(self, x, cos, sin, adaln, transformer_options=None):
        """x (B, L, D) the residual stream (float32 under float16, the compute dtype otherwise); adaln (B, 1, A)."""
        dtype = adaln.dtype
        half = dtype == torch.float16
        scale = HALF_SCALE if half else 1.0
        mod = self.adaln_modulation(adaln).float()
        scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
        gate_msa, gate_mlp = torch.tanh(gate_msa), torch.tanh(gate_mlp)

        a = (_norm(self.attention_norm1, x) * scale_msa).to(dtype)
        y = self.attention(a, cos, sin, transformer_options, scale)
        x = x + (gate_msa * _norm(self.attention_norm2, y.float() / scale)).to(x.dtype)

        m = (_norm(self.ffn_norm1, x) * scale_mlp).to(dtype)
        y = self.feed_forward(m, scale)
        x = x + (gate_mlp * _norm(self.ffn_norm2, y.float() / scale)).to(x.dtype)
        return x


class EmbedScalar(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)

    def forward(self, t, dtype):
        return self.mlp_out(F.silu(self.mlp_in(sinusoidal_embedding(t, self.dim).to(dtype))))


class FinalLayer(nn.Module):
    def __init__(self, dim, out_channels, adaln_dim):
        super().__init__()
        self.linear = nn.Linear(dim, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adaln_dim, dim, bias=True)

    def forward(self, x, adaln):
        scale = 1.0 + self.adaln_modulation(F.silu(adaln)).float()
        y = F.layer_norm(x.float(), (x.shape[-1],), eps=FINAL_EPS) * scale
        return self.linear(y.to(adaln.dtype))


class IdeogramDiT(nn.Module):
    """Ideogram 4 (ref_in_channels 0) and Ideogram 4.6 (ref_in_channels 512) in one class."""

    def __init__(self, in_channels=128, num_layers=34, num_attention_heads=18, attention_head_dim=HEAD_DIM,
                 intermediate_size=12288, adaln_dim=512, llm_features_dim=53248, rope_theta=5000000,
                 mrope_section=(24, 20, 20), norm_eps=1e-5, ref_in_channels=0, stacked_qkv=True, stacked_ffn=False,
                 **kwargs):
        super().__init__()
        dim = num_attention_heads * attention_head_dim
        self.dim = dim
        self.in_channels = in_channels
        self.heads = num_attention_heads
        self.head_dim = attention_head_dim
        self.rope_theta = rope_theta
        self.mrope_section = tuple(mrope_section)
        self.text_dim = llm_features_dim

        self.input_proj = nn.Linear(in_channels, dim, bias=True)
        self.llm_cond_norm = nn.RMSNorm(llm_features_dim, eps=TEXT_EPS)
        self.llm_cond_proj = nn.Linear(llm_features_dim, dim, bias=True)
        self.t_embedding = EmbedScalar(dim)
        self.adaln_proj = nn.Linear(dim, adaln_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, dim)
        self.has_references = bool(ref_in_channels)
        if self.has_references:
            self.ref_latent_proj = nn.Linear(ref_in_channels, dim, bias=True)
            self.reference_latent_indicator = nn.Embedding(2, dim)
        self.layers = nn.ModuleList([Block(dim, num_attention_heads, intermediate_size, adaln_dim, norm_eps,
                                           stacked_qkv, stacked_ffn) for _ in range(num_layers)])
        self.final_layer = FinalLayer(dim, in_channels, adaln_dim)

    # --- the pieces of a forward, also used by guidance.py

    def roles(self, device):
        """The embedding added to a text, picture and reference token: embed_image_indicator by whether a token is the
        picture being made, plus (4.6) reference_latent_indicator by whether it is a reference. float32."""
        image = self.embed_image_indicator(torch.arange(2, device=device)).float()
        text, picture, reference = image[0], image[1], None
        if self.has_references:
            mark = self.reference_latent_indicator(torch.arange(2, device=device)).float()
            text, picture, reference = text + mark[0], picture + mark[0], image[0] + mark[1]
        return text, picture, reference

    def time_embedding(self, sigma, dtype):
        """sigma (B,) -> adaln (B, 1, A). The model's time runs from noise (0) to the picture (1): 1 - sigma."""
        t = 1.0 - sigma.to(torch.float32)
        return F.silu(self.adaln_proj(self.t_embedding(t, dtype)))[:, None]

    def text_tokens(self, context, dtype):
        """context (B, T, 53248) -> (B, T, D). The norm over the 53248 features runs in float32: Qwen3-VL's hidden
        states hold values near 1e4 whose squares a float16 sum cannot hold."""
        normed = _norm(self.llm_cond_norm, context).to(dtype)
        return self.llm_cond_proj(normed)

    def sequence(self, x, context, references, dtype, image_only=False):
        """The packed input (B, L, D) and its positions: [text, references, picture]; image_only drops the text and
        the references (the unconditional pass of Ideogram 4's guidance)."""
        device = x.device
        gh, gw = x.shape[-2:]
        role_text, role_picture, role_reference = self.roles(device)
        parts, grids, text_len = [], [], 0
        if not image_only and context is not None and context.shape[1]:
            if references and self.has_references and context.shape[1] > GENERATION_TOKENS:
                context = context[:, :-GENERATION_TOKENS]
            parts.append(self.text_tokens(context.to(device), dtype) + role_text.to(dtype))
            text_len = context.shape[1]
        if not image_only and self.has_references:
            for ref in references or ():
                tokens, rh, rw = to_reference_tokens(ref.to(device=device, dtype=dtype))
                tokens = self.ref_latent_proj(tokens) + role_reference.to(dtype)
                parts.append(tokens.expand(x.shape[0], -1, -1))
                grids.append((rh, rw))
        parts.append(self.input_proj(to_tokens(x).to(dtype)) + role_picture.to(dtype))
        return torch.cat(parts, dim=1), (text_len, gh, gw, tuple(grids))

    def run(self, h, layout, adaln, transformer_options=None):
        """The blocks and the final layer over a packed sequence -> the picture's velocity (B, 128, gh, gw), Forge's
        sign (the model's time and velocity point from noise to picture, Forge's sigma the other way)."""
        text_len, gh, gw, grids = layout
        cos, sin = rope_table(text_len, gh, gw, self.head_dim, self.rope_theta, self.mrope_section, h.device, grids)
        if adaln.dtype == torch.float16:
            h = h.float()
        options = dict(transformer_options or {})
        options["total_blocks"] = len(self.layers)
        options["block_type"] = "single"
        from . import regional_lora

        # a LoRA tagged inside an element of the caption acts only in its box (regional_lora.py); the projections
        # that built h ran before, so their part is taken away by the same hooks through sequence() below
        try:
            for i, block in enumerate(self.layers):
                options["block_index"] = i
                h = block(h, cos, sin, adaln, options)
            out = self.final_layer(h[:, h.shape[1] - gh * gw:], adaln)
        finally:
            regional_lora.end()
        return -to_latent(out.float(), gh, gw)

    def compute(self, x, timestep, context, transformer_options=None, ref_latents=None, image_only=False):
        """The velocity of a batch whose rows all take the same pass: with the prompt (and for Ideogram 4.6 the
        reference pictures, by default the ones of this generation), or image_only."""
        dtype = context.dtype if context is not None else x.dtype
        if ref_latents is None and self.has_references and not image_only:
            from . import references

            ref_latents = references.current()
        adaln = self.time_embedding(timestep.to(x.device), dtype)
        from . import regional_lora

        # the regional LoRA weights of this pass, before the input projections run (they take part too)
        gh, gw = x.shape[-2:]
        text_len = 0 if image_only or context is None else context.shape[1]
        grids = () if image_only or not self.has_references else tuple(
            ((r.shape[-2] + 1) // 2, (r.shape[-1] + 1) // 2) for r in (ref_latents or ()))
        if grids and text_len > GENERATION_TOKENS:
            text_len -= GENERATION_TOKENS
        regional_lora.begin(self, (text_len, gh, gw, grids), x.shape[0], transformer_options, x.device, dtype)
        try:
            h, layout = self.sequence(x, context, ref_latents, dtype, image_only)
        except Exception:
            regional_lora.end()
            raise
        return self.run(h, layout, adaln, transformer_options).to(x.dtype)

    def forward(self, x, timestep, context=None, transformer_options=None, ref_latents=None, **kwargs):
        """x (B, 128, H, W), timestep (B,) = sigma, context (B, T, 53248) -> velocity (B, 128, H, W) in x's dtype.
        With Ideogram 4's guidance on, the unconditional rows of the batch take its image-only pass (guidance.py)."""
        from . import guidance

        routed = guidance.route(self, x, timestep, context, transformer_options, ref_latents)
        if routed is not None:
            return routed
        return self.compute(x, timestep, context, transformer_options, ref_latents)
