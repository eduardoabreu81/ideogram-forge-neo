# Ideogram for Forge Neo
# Ideogram's JSON captions: the structured prompts both models were trained on (docs/prompting.md of Ideogram 4 and
# 4.6, Apache-2.0).
#
#   text-to-image   {"high_level_description", "style_description": {...}, "compositional_deconstruction":
#                    {"background", "elements": [{"type": "obj"|"text", "bbox": [ymin, xmin, ymax, xmax], ...}]}}
#   edits (4.6)     {"instruction_caption": {"high_level_instruction", "content_change_instructions", ...}}
#
# The model was trained on one fixed key order and on minified JSON written with ensure_ascii=False. prepare() puts a
# caption in that form (known keys in the trained order, the others after them, colours as upper-case #RRGGBB, boxes
# as whole numbers on the 0..1000 grid) and reports what Ideogram's own verifier still finds wrong. Anything that is not
# a JSON object goes through untouched. Text around the object (a LoRA's trigger words, say) is kept after it.
#
# The other helpers build captions from boxes, for the Regional Boxes panel and the Visual JSON builder.

import json
import re

from .vendor.caption_verifier import CaptionVerifier

TOP = ("high_level_description", "style_description", "compositional_deconstruction")
STYLE_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
STYLE_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
COMPOSITION = ("background", "elements")
ELEMENT_OBJ = ("type", "bbox", "desc", "color_palette")
ELEMENT_TEXT = ("type", "bbox", "text", "desc", "color_palette")
INSTRUCTION = ("high_level_instruction", "content_change_instructions", "content_that_stay_the_same",
               "style_change_instructions", "style_that_stay_the_same")
ENTRY = ("type", "desc")
GRID = 1000
HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")

_verifier = CaptionVerifier()
_reported: set = set()


def _ordered(obj: dict, order) -> dict:
    out = {k: obj[k] for k in order if k in obj}
    out.update({k: v for k, v in obj.items() if k not in out})
    return out


def _palette(values):
    if not isinstance(values, list):
        return values
    out = []
    for value in values:
        m = HEX.match(value.strip()) if isinstance(value, str) else None
        out.append(f"#{m.group(1).upper()}" if m else value)
    return out


def _bbox(values):
    if not isinstance(values, list) or len(values) != 4:
        return values
    try:
        return [min(GRID, max(0, int(round(float(v))))) for v in values]
    except (TypeError, ValueError):
        return values


def normalize(caption: dict) -> dict:
    """A caption in the trained form: keys in order, colours upper-case, boxes whole numbers on the grid."""
    if not isinstance(caption, dict):
        return caption
    if "instruction_caption" in caption and isinstance(caption["instruction_caption"], dict):
        ic = _ordered(caption["instruction_caption"], INSTRUCTION)
        for key in INSTRUCTION[1:]:
            if isinstance(ic.get(key), list):
                ic[key] = [_ordered(e, ENTRY) if isinstance(e, dict) else e for e in ic[key]]
        return _ordered({**caption, "instruction_caption": ic}, ("instruction_caption",))
    out = _ordered(caption, TOP)
    style = out.get("style_description")
    if isinstance(style, dict):
        style = _ordered(style, STYLE_ART if "art_style" in style and "photo" not in style else STYLE_PHOTO)
        if "color_palette" in style:
            style["color_palette"] = _palette(style["color_palette"])
        out["style_description"] = style
    composition = out.get("compositional_deconstruction")
    if isinstance(composition, dict):
        composition = _ordered(composition, COMPOSITION)
        elements = composition.get("elements")
        if isinstance(elements, list):
            fixed = []
            for element in elements:
                if isinstance(element, dict):
                    element = _ordered(element, ELEMENT_TEXT if element.get("type") == "text" else ELEMENT_OBJ)
                    if "bbox" in element:
                        element["bbox"] = _bbox(element["bbox"])
                    if "color_palette" in element:
                        element["color_palette"] = _palette(element["color_palette"])
                fixed.append(element)
            composition["elements"] = fixed
        out["compositional_deconstruction"] = composition
    return out


def dumps(caption) -> str:
    """Minified, with ensure_ascii=False, as the training captions were written."""
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


def split(text: str):
    """(before, caption dict, after) for the first JSON object in text, or None when there is none."""
    if not isinstance(text, str) or "{" not in text:
        return None
    start = text.index("{")
    try:
        obj, end = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return text[:start], obj, text[start + end:]


def is_json(text: str) -> bool:
    parts = split(text)
    return parts is not None and not parts[0].strip()


def check(caption: dict) -> list[str]:
    return _verifier.verify(caption)


def prepare(text: str) -> str:
    """The prompt the model reads: a JSON caption (the whole prompt, or the prompt's start) in the trained form; what
    the verifier still finds wrong goes to the console once per caption."""
    parts = split(text)
    if parts is None or parts[0].strip():
        return text
    _, caption, after = parts
    caption = normalize(caption)
    problems = check(caption)
    out = dumps(caption)
    if problems and out not in _reported:
        _reported.add(out)
        if len(_reported) > 512:
            _reported.clear()
        print("[Ideogram] the JSON caption does not follow Ideogram's schema, the model may follow it less closely:")
        for problem in problems[:12]:
            print(f"            {problem}")
    after = after.strip()
    return out + (" " + after if after else "")


# --- captions cut at their "#" colors

# "#" and "//" start a comment that runs to the end of the line, "/* */" encloses one: Forge Neo strips them (Settings >
# "Enable comments", on by default) and sd-dynamic-prompts cuts at "#" too. That takes a caption's hex colors
# ("#F2E3C6") with the rest of the line, which for a minified caption is the rest of the caption: the model then reads a
# broken JSON and draws the placeholder its training set had for blocked pictures. Forge still holds the prompt as
# written (p.prompt), so when the prompt the model would get is the caption as written less its comments (and braces),
# the caption as written is used instead; anything else done to it (a wildcard, a variant) makes them differ, and the
# prompt is left as it came. The same fix as the MOSS-Image and Ming-Image extensions'.
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_COMMENT = re.compile(r"[^\S\n]*(#|//).*")
_SPACES = re.compile(r"\s+")


def _without_comments_and_braces(text: str) -> str:
    text = _COMMENT.sub("", _BLOCK_COMMENT.sub("", text))
    return _SPACES.sub(" ", text.replace("{", "").replace("}", "")).strip()


def recover_from_comments(written, processed: str) -> str:
    """processed, or the prompt as written when processed is only its caption less "#" comments (and braces)."""
    if not isinstance(written, str) or processed == written or not is_json(written):
        return processed
    if _without_comments_and_braces(written) != _without_comments_and_braces(processed):
        return processed
    return written


# --- captions from boxes


def to_grid(x: float, y: float, w: float, h: float, width: float, height: float) -> list[int]:
    """A box in pixels (left, top, width, height) on a width x height picture -> [ymin, xmin, ymax, xmax] on 0..1000."""
    def scale(value, size):
        return min(GRID, max(0, int(round(value / size * GRID)))) if size else 0

    return [scale(y, height), scale(x, width), scale(y + h, height), scale(x + w, width)]


def from_grid(bbox, width: float, height: float) -> tuple[float, float, float, float]:
    """[ymin, xmin, ymax, xmax] on 0..1000 -> (left, top, width, height) in pixels."""
    ymin, xmin, ymax, xmax = bbox
    return xmin / GRID * width, ymin / GRID * height, (xmax - xmin) / GRID * width, (ymax - ymin) / GRID * height


def build(background: str, elements: list[dict], high_level: str = "", style: dict | None = None) -> dict:
    """A text-to-image caption from its parts; elements as {"type", "bbox", "text"?, "desc", "color_palette"?}."""
    caption = {}
    if high_level:
        caption["high_level_description"] = high_level
    if style:
        caption["style_description"] = {k: v for k, v in style.items() if v not in (None, "", [])}
    caption["compositional_deconstruction"] = {"background": background or "", "elements": elements or []}
    return normalize(caption)
