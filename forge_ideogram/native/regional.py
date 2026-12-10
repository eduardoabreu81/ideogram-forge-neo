# Ideogram for Forge Neo
# Regional LoRA, the parts that need no Forge: a LoRA tagged inside one element of an Ideogram JSON caption acts only
# inside that element's box (and on that element's own text tokens); a LoRA tagged anywhere else stays global.
#
# The caption places each element with its bbox ([ymin, xmin, ymax, xmax] on the 0-1000 grid), and the DiT runs
# [text | references | picture] through one sequence, so no attention bias is needed. Forge merges (or applies on the
# fly) every LoRA into the linear layers:
#     full(x) = base(x) + sum_r delta_r(x),    delta_r(x) = (x @ down_r^T) @ up_r^T * scale_r
# and taking LoRA r away from the tokens outside its region is
#     out = full(x) - (1 - w_r[token]) * delta_r(x)
# with w_r = 1 on the picture's tokens inside its elements' boxes and on those elements' text tokens, 0 elsewhere (the
# rest of the prompt, the reference pictures). Layers with no token axis (the time modulation) keep the LoRA whole.
#
# The JSON scanner, the extra-network mentions, the token spans, the box mask and the low-rank arithmetic are those of
# the MOSS-Image extension's regional.py (same author, AGPL-3.0), whose approach is SillySilk's MOSS Regional LoRA
# (Forge-Neo-Silk-Custom, AGPL-3.0); the element and sequence layout are Ideogram's.

import json
import math
import re
from dataclasses import dataclass, field

import torch

# Forge's extra network syntax (modules/extra_networks.re_extra_net): <type:name[:args...]>
NETWORK = re.compile(r"<(\w+):([^>]+)>")


@dataclass(frozen=True)
class Mention:
    name: str
    unet: float  # the strength Forge loads the LoRA at, for the model (not the text encoder)


def mentions(text: str, default: float = 1.0) -> list[Mention]:
    """The <lora:...> tags in text, with the unet strength Forge gives each (extra_networks_lora.activate): the 2nd
    argument is the text encoder's, the 3rd the model's (else the 2nd), te= and unet= override them."""
    found = []
    for kind, args in NETWORK.findall(str(text or "")):
        if kind != "lora":
            continue
        parts = args.split(":")
        positional = [p for p in parts if "=" not in p]
        named = dict(p.split("=", 1) for p in parts if "=" in p)
        if not positional or not positional[0]:
            continue
        try:
            te = (0.0 if "@" in positional[1] else float(positional[1])) if len(positional) > 1 else float(default)
            te = float(named.get("te", te))
            unet = float(positional[2]) if len(positional) > 2 else te
            unet = float(named.get("unet", unet))
        except ValueError:
            continue
        found.append(Mention(positional[0], unet))
    return found


def strip_networks(text: str) -> str:
    """The text as Forge hands it to the text engine: every extra network tag removed in place."""
    return NETWORK.sub("", str(text or ""))


class _Scanner:
    """A JSON reader that keeps where each value starts and ends. Objects are dicts of key -> (value, start, end),
    lists are lists of (value, start, end)."""

    def __init__(self, text: str, at: int = 0):
        self.s = text
        self.i = at

    def space(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\r\n":
            self.i += 1

    def value(self):
        self.space()
        start = self.i
        c = self.s[self.i]
        if c == "{":
            v = self.obj()
        elif c == "[":
            v = self.arr()
        elif c == '"':
            v = self.string()
        else:
            v = self.scalar()
        return v, start, self.i

    def obj(self):
        out = {}
        self.i += 1
        self.space()
        if self.s[self.i] == "}":
            self.i += 1
            return out
        while True:
            self.space()
            key = self.string()
            self.space()
            if self.s[self.i] != ":":
                raise ValueError(f"expected ':' at {self.i}")
            self.i += 1
            out[key] = self.value()
            self.space()
            c = self.s[self.i]
            self.i += 1
            if c == "}":
                return out
            if c != ",":
                raise ValueError(f"expected ',' or '}}' at {self.i - 1}")

    def arr(self):
        out = []
        self.i += 1
        self.space()
        if self.s[self.i] == "]":
            self.i += 1
            return out
        while True:
            out.append(self.value())
            self.space()
            c = self.s[self.i]
            self.i += 1
            if c == "]":
                return out
            if c != ",":
                raise ValueError(f"expected ',' or ']' at {self.i - 1}")

    def string(self):
        if self.s[self.i] != '"':
            raise ValueError(f"expected a string at {self.i}")
        start = self.i
        self.i += 1
        while self.s[self.i] != '"':
            self.i += 2 if self.s[self.i] == "\\" else 1
        self.i += 1
        try:
            return json.loads(self.s[start:self.i])
        except ValueError:  # an escape JSON does not know, such as Forge's \( : the raw text is enough here
            return self.s[start + 1:self.i - 1]

    _SCALAR = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null")

    def scalar(self):
        m = self._SCALAR.match(self.s, self.i)
        if not m:
            raise ValueError(f"unexpected character at {self.i}")
        self.i = m.end()
        token = m.group(0)
        return {"true": True, "false": False, "null": None}.get(token, float(token) if token[0] in "-0123456789" else token)

@dataclass
class Element:
    start: int  # the span of the element's {...} in the text
    end: int
    box: tuple[float, float, float, float] | None  # (top, left, bottom, right) shares of the picture
    loras: list[Mention] = field(default_factory=list)


def parse_elements(text: str) -> list[Element] | None:
    """The elements of the Ideogram caption the text starts with (after any whitespace), or None without one."""
    text = str(text or "")
    start = len(text) - len(text.lstrip())
    if not text[start:].startswith("{"):
        return None
    try:
        root, _, _ = _Scanner(text, start).value()
    except (ValueError, IndexError):
        return None
    composition = root.get("compositional_deconstruction") if isinstance(root, dict) else None
    if not composition or not isinstance(composition[0], dict) or "elements" not in composition[0]:
        return None
    listed = composition[0]["elements"][0]
    if not isinstance(listed, list):
        return None
    out = []
    for value, s, e in listed:
        if not isinstance(value, dict):
            return None
        box = None
        if "bbox" in value and isinstance(value["bbox"][0], list) and len(value["bbox"][0]) == 4:
            numbers = [v for v, _, _ in value["bbox"][0]]
            if all(isinstance(n, float) for n in numbers):
                ymin, xmin, ymax, xmax = (min(max(n / 1000.0, 0.0), 1.0) for n in numbers)
                if ymax > ymin and xmax > xmin:
                    box = (ymin, xmin, ymax, xmax)
        out.append(Element(s, e, box, mentions(text[s:e])))
    return out


def global_names(text: str, elements: list[Element]) -> set[str]:
    """The LoRAs tagged outside every element (the description, the background, the words after the caption)."""
    outside, last = [], 0
    for element in elements:
        outside.append(text[last:element.start])
        last = element.end
    outside.append(text[last:])
    return {m.name for m in mentions("".join(outside))}


def token_spans(offsets, char_spans) -> list[list[int]]:
    """For each (start, end) span of characters, the tokens wholly inside it: a token that straddles two items, such
    as '},{', belongs to neither."""
    return [[t for t, (a, b) in enumerate(offsets) if a >= cs and b <= ce and b > a] for cs, ce in char_spans]


def box_mask(box, height: int, width: int, device=None) -> torch.Tensor:
    """(height * width,) 1 on the latent cells a (top, left, bottom, right) box covers, at least one cell."""
    top, left, bottom, right = box
    mask = torch.zeros(height, width, dtype=torch.float32, device=device)
    r0 = min(math.floor(top * height), height - 1)
    c0 = min(math.floor(left * width), width - 1)
    r1 = max(math.ceil(bottom * height), r0 + 1)
    c1 = max(math.ceil(right * width), c0 + 1)
    mask[r0:r1, c0:c1] = 1.0
    return mask.flatten()

def sequence_weights(spec_elements, boxes, element_tokens, rows_cond, text_len: int, ref_len: int, gh: int, gw: int,
                     device=None) -> torch.Tensor:
    """(specs, rows, text_len + ref_len + gh * gw): where each regional LoRA keeps acting, for the sequence
    [text, references, picture]. element_tokens: per element, its text tokens, or None when the text of this pass is
    not the caption (the negative prompt, Ideogram 4's image-only pass): then only the picture is weighted. rows_cond:
    per row, True for the positive prompt (only its rows get the elements' text)."""
    image = gh * gw
    out = torch.zeros(len(spec_elements), len(rows_cond), text_len + ref_len + image, dtype=torch.float32, device=device)
    for s, items in enumerate(spec_elements):
        region = torch.zeros(image, dtype=torch.float32, device=device)
        for i in items:
            region = torch.maximum(region, box_mask(boxes[i], gh, gw, device))
        out[s, :, text_len + ref_len:] = region
        if element_tokens is None or not text_len:
            continue
        text = torch.zeros(text_len, dtype=torch.float32, device=device)
        for i in items:
            ids = [t for t in element_tokens[i] if t < text_len]
            if ids:
                text[ids] = 1.0
        for r, cond in enumerate(rows_cond):
            if cond:
                out[s, r, :text_len] = text
    return out


# ---- the low-rank arithmetic ----


@dataclass
class LowRank:
    up: torch.Tensor  # (out, rank)
    down: torch.Tensor  # (rank, in)
    scale: float  # strength * alpha / rank

    def to(self, device, dtype) -> "LowRank":
        return LowRank(self.up.to(device=device, dtype=dtype), self.down.to(device=device, dtype=dtype), self.scale)


def extract_lowrank(weights, strength: float = 1.0) -> LowRank | None:
    """weights = (up, down, alpha, mid, dora_scale, reshape), as Forge's LoRAAdapter keeps them; None for anything but
    a plain two-dimensional LoRA (LoCon mid weights, DoRA, reshapes stay global)."""
    up, down, alpha, mid, dora_scale, reshape = weights
    if mid is not None or dora_scale is not None or reshape is not None:
        return None
    if up.dim() != 2 or down.dim() != 2:
        return None
    rank = down.shape[0]
    a = float(alpha) / rank if alpha is not None else 1.0
    return LowRank(up, down, float(strength) * a)


def stack(parts, out_dim: int) -> LowRank:
    """Low-rank pieces that each land on a slice of a fused weight's rows ((start, size), LowRank) as one LowRank: a
    q, k or v LoRA on Ideogram's stacked qkv projection."""
    rank = sum(lr.down.shape[0] for _, lr in parts)
    up = torch.zeros(out_dim, rank, dtype=parts[0][1].up.dtype)
    r = 0
    for (start, size), lr in parts:
        k = lr.down.shape[0]
        up[start:start + size, r:r + k] = lr.up * lr.scale
        r += k
    return LowRank(up, torch.cat([lr.down for _, lr in parts], dim=0), 1.0)


def combine(parts, out_dim: int) -> LowRank:
    """Every low-rank piece a LoRA file puts on one weight, as one LowRank. parts: [(offset, LowRank)], offset None for
    a piece on the whole weight, else Forge's (dim, start, size) slice. A file can carry both for Ideogram's stacked
    qkv: attention.qkv on all of it and to_q, to_k, to_v on its thirds."""
    if len(parts) == 1 and parts[0][0] is None:
        return parts[0][1]
    return stack([((0, out_dim) if offset is None else (offset[1], offset[2]), lr) for offset, lr in parts], out_dim)


def delta(x: torch.Tensor, lr: LowRank) -> torch.Tensor:
    return ((x @ lr.down.t()) @ lr.up.t()) * lr.scale


def add_weighted(out: torch.Tensor, x: torch.Tensor, pairs) -> torch.Tensor:
    """out + sum_r w_r * delta_r(x); pairs [(LowRank, w)] with w of shape (B, L) for x of shape (B, L, in), or None for
    the whole output (a global LoRA, or an input with no token axis)."""
    for lr, w in pairs:
        h = x @ lr.down.t()
        h = h * lr.scale if w is None else h * (w * lr.scale).to(h.dtype).unsqueeze(-1)
        out = out + h.to(out.dtype) @ lr.up.t().to(out.dtype)
    return out


def subtract_outside(out: torch.Tensor, x: torch.Tensor, pairs) -> torch.Tensor:
    """out - sum_r (1 - w_r) * delta_r(x); pairs [(LowRank, w)] with w of shape (B, L) for x of shape (B, L, in).

    The (1 - w) factor and the scale go into the small (..., rank) product, and the sum lands in out in place when out
    is contiguous (no second activation-sized tensor)."""
    flat = out.reshape(-1, out.shape[-1])
    in_place = flat.data_ptr() == out.data_ptr() and out.is_contiguous()
    for lr, w in pairs:
        keep = ((1.0 - w) * lr.scale).to(x.dtype)
        h = ((x @ lr.down.t()) * keep.unsqueeze(-1)).to(out.dtype)
        up = lr.up.t().to(out.dtype)
        if in_place:
            flat.addmm_(h.reshape(-1, h.shape[-1]), up, alpha=-1.0)
        else:
            out = out - h @ up
    return out
