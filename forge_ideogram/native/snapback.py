# Ideogram for Forge Neo
# Snapback, which Ideogram 4.6's pipeline runs after every edit (snapback.py of Ideogram 4.6, Apache-2.0): an edit model
# draws the whole picture again, so even what it was told to keep comes back slightly different, and over a chain of
# edits that adds up. Snapback marks what the edit changed (the difference of the two pictures, blurred so re-drawn
# texture does not count), blends the edit in over a feathered edge around that, matches the edit's shade to the
# original's just outside it, and takes every other pixel from the original unchanged.
#
# It runs for an Ideogram 4.6 edit in img2img with Enable Reference on (the whole picture; inpainting has its own mask).
# When the edit was made at the picture's own size on the 32-pixel grid (settings: edit at the picture's own size) the
# result is first brought back to the picture's size, as the pipeline does.
#
# With the stand-alone Snapback extension installed (forge_snapback), this one steps aside and answers its question,
# snapback_info (interface version 1), instead.

import sys

import numpy as np
from PIL import Image

from . import settings

PRESET = "Ideogram 4.6"
API_VERSION = 1


def diff_snapback(output: Image.Image, reference: Image.Image, *, change_thr: float, blur: float, feather: float,
                  shade_match: bool = True) -> Image.Image:
    """The pipeline's diff_snapback, without the mask and change_reference arguments it does not use for edits."""
    import cv2

    out = np.asarray(output.convert("RGB"), np.float32)
    ref_img = reference.convert("RGB")
    if ref_img.size != output.size:
        ref_img = ref_img.resize(output.size, Image.Resampling.LANCZOS)
    ref = np.asarray(ref_img, np.float32)

    d = np.abs(out - ref).mean(-1)
    if blur > 0:
        d = cv2.GaussianBlur(d, (0, 0), blur)
    core = (d >= change_thr).astype(np.uint8)

    if feather > 0:
        dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
        a = np.clip(1.0 - dist / feather, 0.0, 1.0)
        a = a * a * (3 - 2 * a)
    else:
        a = core.astype(np.float32)

    if shade_match and core.any():
        ksz = 2 * max(int(round(feather)), 1) + 1
        ring = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))).astype(bool)
        ring &= ~core.astype(bool)
        if ring.sum() > 50:
            lo = np.asarray(cv2.cvtColor(out.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))
            lr = np.asarray(cv2.cvtColor(ref.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))
            for c in range(3):
                lo[..., c] += float(lr[..., c][ring].mean() - lo[..., c][ring].mean())
            rgb = cv2.cvtColor(lo, cv2.COLOR_LAB2RGB)
            out = np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8), np.float32)

    a = a[..., None]
    return Image.fromarray((ref * (1 - a) + out * a).clip(0, 255).astype(np.uint8))


def is_edit(p) -> bool:
    """An Ideogram 4.6 img2img edit of the whole picture."""
    model = getattr(p, "sd_model", None)
    if not getattr(model, "ideogram_references", False) or not settings.references_enabled():
        return False
    if not getattr(p, "init_images", None) or getattr(p, "image_mask", None) is not None:
        return False
    return True


def original(p) -> Image.Image | None:
    images = getattr(p, "init_images", None) or []
    return images[0].convert("RGB") if images else None


def restore_size(p, image: Image.Image) -> Image.Image:
    """The edit at the original picture's size, when it was made at the picture's own size on the token grid."""
    size = getattr(p, "ideogram_original_size", None)
    if size and image.size != tuple(size):
        return image.resize(tuple(size), Image.Resampling.BICUBIC)
    return image


def edit_info(p, image: Image.Image):
    """The answer to the stand-alone Snapback extension: None when the picture is not an edit."""
    if not is_edit(p):
        return None
    reference = original(p)
    if reference is None:
        return None
    if reference.size != image.size:
        reference = reference.resize(image.size, Image.Resampling.LANCZOS)
    return {"version": API_VERSION, "reference": reference, "seen_size": image.size, "preset": PRESET,
            "params": {"threshold": settings.snapback_threshold(), "blur": settings.snapback_blur(),
                       "feather": settings.snapback_feather()},
            "align": "none"}


def standalone_installed() -> bool:
    return "forge_snapback" in sys.modules


def postprocess_image(p, pp) -> None:
    """scripts' postprocess_image: the edit at the picture's size, then snapback (unless Snapback does it)."""
    if not is_edit(p):
        return
    image = restore_size(p, pp.image)
    if settings.snapback_enabled() and not standalone_installed():
        reference = original(p)
        if reference is not None:
            image = diff_snapback(image, reference, change_thr=settings.snapback_threshold(),
                                  blur=settings.snapback_blur(), feather=settings.snapback_feather(),
                                  shade_match=settings.snapback_shade())
            p.extra_generation_params["Ideogram snapback"] = (
                f"threshold {settings.snapback_threshold():g}, blur {settings.snapback_blur():g}, "
                f"feather {settings.snapback_feather():g}")
    pp.image = image
