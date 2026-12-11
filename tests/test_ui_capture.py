"""The img2img picture the Magic Prompt reads is ForgeCanvas's background image, not its HTML block."""

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_ideogram.native import sampling  # noqa: E402


def _component(elem_id=None, elem_classes=None):
    return SimpleNamespace(elem_id=elem_id, elem_classes=elem_classes)


def test_img2img_image_is_the_canvas_background():
    sampling.reset()
    html = _component("img2img_image")
    foreground = _component("uuid_x", ["logical_image_foreground"])
    background = _component("uuid_x", ["logical_image_background"])
    later = _component("uuid_y", ["logical_image_background"])  # another canvas (inpaint): not the img2img picture
    for c in (html, foreground, background, later):
        sampling.capture(c)
    assert sampling.COMPONENTS["img2img_image"] is background
    sampling.reset()


def test_prompt_components_are_still_kept():
    sampling.reset()
    prompt = _component("img2img_prompt")
    sampling.capture(prompt)
    assert sampling.COMPONENTS["img2img_prompt"] is prompt
    sampling.reset()
