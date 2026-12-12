# Ideogram for Forge Neo
# A LoRA applied as forward hooks for as long as a block of code runs, without merging it into any weight: Ideogram 4's
# unconditional LoRA during the unconditional pass only (guidance.py), and Ideogram 4.6's Magic Prompt LoRA on the
# text encoder while it writes a caption (magic_prompt.py).
#
# For every layer it names, out += (x @ A^T) @ B^T * scale * strength, scale = alpha / rank (1 without alpha). A LoRA of
# a stacked layer (qkv) reaches separate projections (to_q, to_k, to_v) through its thirds of B, and a LoRA of a
# separate projection reaches its part of a stacked one.

import torch

# (down, up) names of the two matrices, PEFT's and kohya's
PAIR_NAMES = (("lora_A", "lora_B"), ("lora_down", "lora_up"))
DIT_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")


def layer_name(name: str, prefixes, renames=()) -> str:
    """A LoRA's layer name as the module's: known prefixes removed (repeatedly), then renames applied (first match)."""
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if name.startswith(prefix):
                name, changed = name[len(prefix):], True
    for old, new in renames:
        if name.startswith(old):
            return new + name[len(old):]
    return name


class LoraDelta:
    """A LoRA as forward hooks that add (x @ A^T) @ B^T * strength to the outputs of the layers it names, for as long
    as it is applied. Keys "diffusion_model.<layer>.lora_A.weight" / "lora_B.weight" (ostris' format), with
    "transformer." and bare names too; a layer this DiT runs stacked (qkv from to_q/to_k/to_v, w13 from w1/w3) takes
    its part of the rows."""

    STACKED = {"attention.to_q": ("attention.qkv", 0, 3), "attention.to_k": ("attention.qkv", 1, 3),
               "attention.to_v": ("attention.qkv", 2, 3), "feed_forward.w1": ("feed_forward.w13", 0, 2),
               "feed_forward.w3": ("feed_forward.w13", 1, 2)}
    SPLIT = {"attention.qkv": ("attention.to_q", "attention.to_k", "attention.to_v"),
             "feed_forward.w13": ("feed_forward.w1", "feed_forward.w3")}

    def __init__(self, tensors: dict, strength: float = 1.0, prefixes=DIT_PREFIXES, renames=()):
        self.strength = strength
        self.pairs = {}  # layer -> (A, B, alpha scale)
        for key in tensors:
            for down_name, up_name in PAIR_NAMES:
                if key.endswith(f".{down_name}.weight"):
                    break
            else:
                continue
            base = key[: -len(f"{down_name}.weight")]
            up_key = base + f"{up_name}.weight"
            if up_key not in tensors:
                continue
            layer = layer_name(base[:-1], prefixes, renames)
            down, up = tensors[key], tensors[up_key]
            alpha = tensors.get(base + "alpha")
            scale = float(alpha) / down.shape[0] if alpha is not None else 1.0
            self.pairs[layer] = (down, up, scale)
        self._device_cache = {}

    def __len__(self):
        return len(self.pairs)

    def _tensors(self, layer, device, dtype):
        key = (layer, str(device), dtype)
        if key not in self._device_cache:
            down, up, scale = self.pairs[layer]
            self._device_cache[key] = (down.to(device=device, dtype=dtype), up.to(device=device, dtype=dtype), scale)
        return self._device_cache[key]

    def targets(self, dit):
        """[(module, [(layer, place)])] for every layer of the LoRA the DiT has. place: None for the whole output,
        (index, count) for a part of a stacked layer, ("split", index, count) for a stacked LoRA on separate layers."""
        modules = dict(dit.named_modules())
        found = {}
        for layer in self.pairs:
            if layer in modules:
                found.setdefault(layer, []).append((layer, None))
                continue
            for suffix, (target, index, count) in self.STACKED.items():
                if layer.endswith(suffix):
                    name = layer[: -len(suffix)] + target
                    if name in modules:
                        found.setdefault(name, []).append((layer, (index, count)))
                    break
            else:
                for suffix, parts in self.SPLIT.items():
                    if layer.endswith(suffix):
                        prefix = layer[: -len(suffix)]
                        for i, part in enumerate(parts):
                            if prefix + part in modules:
                                found.setdefault(prefix + part, []).append((layer, ("split", i, len(parts))))
                        break
        return [(modules[name], parts) for name, parts in found.items()]

    def hook(self, parts):
        delta = self

        def add(module, inputs, output):
            x = inputs[0]
            for layer, place in parts:
                down, up, scale = delta._tensors(layer, x.device, x.dtype)
                if place is not None and place[0] == "split":
                    rows = up.shape[0] // place[2]
                    up = up[place[1] * rows:(place[1] + 1) * rows]
                y = ((x @ down.T) @ up.T * (scale * delta.strength)).to(output.dtype)
                if place is None or place[0] == "split":
                    output = output + y
                else:
                    index, count = place
                    rows = output.shape[-1] // count
                    output = output + torch.nn.functional.pad(y, (index * rows, output.shape[-1] - (index + 1) * rows))
            return output

        return add

    def release(self):
        """Drops the copies on the GPU; the next use makes them again."""
        self._device_cache.clear()

    def applied(self, dit, release: bool = False):
        """The hooks for a with block. release: drop the GPU copies when it ends (Magic Prompt runs once in a while, and
        its 0.84 GB LoRA kept on the GPU is VRAM Forge no longer has for the models); the unconditional LoRA, applied
        at every step, keeps them."""
        delta = self

        class _Applied:
            def __enter__(self):
                self.handles = [module.register_forward_hook(delta.hook(parts)) for module, parts in delta.targets(dit)]
                return self

            def __exit__(self, *exc):
                for handle in self.handles:
                    handle.remove()
                if release:
                    delta.release()
                return False

        return _Applied()
