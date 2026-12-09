# Ideogram for Forge Neo
# Ideogram 4.6's reference pictures, as its pipeline prepares them (pipeline_ideogram4_6.py, Apache-2.0):
#   - every reference is resized so both sides are multiples of 32 pixels (a reference token covers 32 x 32) and its
#     area is at most 4096 x 4096, then encoded to the mean of the autoencoder's posterior, normalized with Ideogram's
#     statistics;
#   - all references of one generation together take at most 20480 tokens;
#   - an edit comes out at the size of the first reference (the edited picture), on that grid.
#
# In Forge the references are the img2img picture (first) and the pictures of ImageStitch, kept as latents the way
# Forge's FLUX.2 engine keeps them and handed to the DiT through dynamic_args.ref_latents.

import contextlib
import math

import torch
import torch.nn.functional as F

from . import settings

MULTIPLE = 32
MAX_PIXELS = 4096 * 4096
MAX_TOKENS = 20480
MIN_SIDE = 256
MAX_SIDE = 8192


def snap_size(width: int, height: int) -> tuple[int, int]:
    """(width, height) of a reference on the token grid, as the pipeline's _snap_reference_size: shrunk to
    MAX_PIXELS when larger, each side floored to a multiple of 32 (at least 32)."""
    scale = min(1.0, (MAX_PIXELS / float(width * height)) ** 0.5)
    return (max(MULTIPLE, int(width * scale) // MULTIPLE * MULTIPLE),
            max(MULTIPLE, int(height * scale) // MULTIPLE * MULTIPLE))


def resize_to(x: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Pixels (B, 3, H, W) in [-1, 1] at another size, bicubic (the pipeline resizes with PIL's bicubic)."""
    if x.shape[-2:] == (height, width):
        return x
    antialias = width < x.shape[-1] or height < x.shape[-2]
    return F.interpolate(x.float(), size=(height, width), mode="bicubic", antialias=antialias).clamp(-1, 1).to(x.dtype)


def own_size(x: torch.Tensor) -> torch.Tensor:
    """A reference at its own size on the token grid."""
    width, height = snap_size(x.shape[-1], x.shape[-2])
    return resize_to(x, width, height)


def edited_picture(x: torch.Tensor) -> torch.Tensor:
    """The img2img picture as a reference. When it is already on the grid it goes in as it is; otherwise its sides are
    padded with their edge pixels to whole tokens, so every pixel keeps the place it has in the output (the model
    keeps what it is not asked to change only when the two line up). Past MAX_PIXELS it is shrunk."""
    height, width = x.shape[-2:]
    if width * height > MAX_PIXELS:
        return own_size(x)
    pad_h, pad_w = (-height) % MULTIPLE, (-width) % MULTIPLE
    if not (pad_h or pad_w):
        return x
    return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")


def tokens_of(latent: torch.Tensor) -> int:
    """Reference tokens of a latent (B, 128, h, w) in Forge's patchified cells: 2 x 2 cells per token."""
    return math.ceil(latent.shape[-2] / 2) * math.ceil(latent.shape[-1] / 2)


def within_budget(latents: list) -> list:
    """The leading references whose tokens fit the model's budget; says so when some do not."""
    kept, total = [], 0
    for latent in latents:
        total += tokens_of(latent)
        if total > MAX_TOKENS:
            print(f"[Ideogram] the reference pictures need more than the model's {MAX_TOKENS} tokens: the first "
                  f"{len(kept)} of {len(latents)} are used (one token is 32 x 32 pixels)")
            break
        kept.append(latent)
    return kept


def current() -> list:
    """The reference latents of this generation (empty with Enable Reference off, or outside Forge)."""
    if not settings.references_enabled():
        return []
    try:
        from backend.args import dynamic_args
    except ImportError:
        return []
    return [r for r in (dynamic_args.ref_latents or []) if r is not None]


@contextlib.contextmanager
def posterior_mean():
    """While open, Forge's autoencoder encodes to the mean of its posterior, as the reference does, instead of a
    sample drawn with an unseeded generator (which would make an edit depend on what ran before)."""
    try:
        from backend.nn import vae as forge_vae
    except ImportError:
        forge_vae = None
    distribution = getattr(forge_vae, "DiagonalGaussianDistribution", None)
    if distribution is None or not hasattr(distribution, "mode"):
        yield
        return
    sample = distribution.sample
    distribution.sample = distribution.mode
    try:
        yield
    finally:
        distribution.sample = sample


def edit_size(width: int, height: int) -> tuple[int, int]:
    """The size Ideogram 4.6 makes an edit of a width x height picture at: the picture's own size on the token grid
    (also a valid output size: a multiple of 16)."""
    return snap_size(width, height)
