# Ideogram for Forge Neo
# Per-model sampling settings and the edit size.
#
# The "ideogram" UI preset carries Ideogram 4's V4_DEFAULT_20 (20 Euler steps at CFG 7, Ideogram 4 Default). Ideogram
# 4.6 is made for 12 steps without guidance on its own schedule (V4_6_TURBO_12); at 20 steps and CFG 7 it overcooks and
# takes three times as long. Forge keeps one set of values per UI preset, not per checkpoint, so:
#   - in the page, selecting an Ideogram 4.6 checkpoint sets Steps, CFG and Schedule type to 12, 1, Ideogram 4.6 when
#     they are still Ideogram 4's defaults, and selecting an Ideogram 4 checkpoint sets them back when they are still
#     Ideogram 4.6's (which model a file is comes from its safetensors header, before it is loaded);
#   - per job (API, a page whose values came back to the defaults), an Ideogram 4.6 job still on Ideogram 4's defaults
#     runs at Ideogram 4.6's, with one console line; the infotext records what ran.
# Any other value is the user's choice and is kept.
#
# The edit size: Ideogram 4.6's pipeline makes an edit at the edited picture's own size on the 32-pixel grid. An img2img
# edit at Denoising strength 1 is made at that size (snapback.py brings the result back to the picture's size).

from . import detect, references, schedule, settings

FOUR = (schedule.DEFAULT[5], schedule.DEFAULT[6], (schedule.DEFAULT[1], schedule.DEFAULT[0]))
FOUR_SIX = (schedule.IDEOGRAM46[5], schedule.IDEOGRAM46[6],
            (schedule.IDEOGRAM46[1], schedule.IDEOGRAM46[0], *schedule.ALIASES["ideogram46"]))
CONTROLS = ("steps", "cfg_scale", "scheduler")
CHECKPOINT = "setting_sd_model_checkpoint"


def _same(value, number) -> bool:
    try:
        return float(value) == float(number)
    except (TypeError, ValueError):
        return False


def matches(values, steps, cfg, scheduler) -> bool:
    return _same(steps, values[0]) and _same(cfg, values[1]) and scheduler in values[2]


def apply_own_settings(p) -> bool:
    """An Ideogram 4.6 job on Ideogram 4's defaults runs at Ideogram 4.6's. Returns whether it switched."""
    if not settings.own_settings_enabled() or not getattr(getattr(p, "sd_model", None), "ideogram_references", False):
        return False
    if not matches(FOUR, getattr(p, "steps", None), getattr(p, "cfg_scale", None), getattr(p, "scheduler", None)):
        return False
    steps, cfg, labels = FOUR_SIX
    p.steps, p.cfg_scale, p.scheduler = steps, cfg, labels[0]
    if getattr(p, "enable_hr", False):
        if _same(getattr(p, "hr_second_pass_steps", None), FOUR[0]):
            p.hr_second_pass_steps = steps
        if _same(getattr(p, "hr_cfg", None), FOUR[1]):
            p.hr_cfg = cfg
        if getattr(p, "hr_scheduler", None) in FOUR[2]:
            p.hr_scheduler = labels[0]
    print(f"[Ideogram] Ideogram 4.6: this job runs at {steps} steps, CFG {cfg:g}, {labels[0]} instead of Ideogram 4's "
          f"defaults (set other values to keep them, or turn this off in {settings.PAGE})")
    return True


def apply_edit_size(p) -> bool:
    """An Ideogram 4.6 img2img edit at Denoising strength 1 is made at the picture's own size on the token grid."""
    from . import snapback

    if not settings.edit_at_own_size() or not snapback.is_edit(p):
        return False
    if float(getattr(p, "denoising_strength", 0.0) or 0.0) < 1.0:
        return False
    width, height = p.init_images[0].size
    size = references.edit_size(width, height)
    if (p.width, p.height) == size:
        return False
    p.ideogram_original_size = (width, height)
    p.width, p.height = size
    p.extra_generation_params["Ideogram edit size"] = f"{size[0]}x{size[1]} (picture {width}x{height})"
    return True


# --- the page switch


def page_values(kind, steps, cfg, scheduler, base=None):
    """(steps, CFG, schedule) the page should show for a newly selected checkpoint of this kind, or None."""
    base = base or (FOUR[0], FOUR[1], FOUR[2][0])
    if kind == detect.IDEOGRAM_46 and matches(FOUR, steps, cfg, scheduler):
        return FOUR_SIX[0], FOUR_SIX[1], FOUR_SIX[2][0]
    if kind == detect.IDEOGRAM_4 and matches(FOUR_SIX, steps, cfg, scheduler):
        return base
    return None


COMPONENTS: dict = {}
BOUND: set = set()
PENDING: set = set()  # "img2img_image" between the canvas's HTML block and its background picture


def _update(value, steps, cfg, scheduler):
    import gradio as gr

    keep = (gr.update(), gr.update(), gr.update())
    if not settings.own_settings_enabled():
        return keep
    try:
        from modules import sd_models

        info = sd_models.get_closet_checkpoint_match(value) if value else None
        chosen = page_values(detect.kind_of_file(info.filename) if info else None, steps, cfg, scheduler)
    except Exception:  # noqa: BLE001 - the page keeps the values it has
        return keep
    return keep if chosen is None else tuple(gr.update(value=v) for v in chosen)


def _bind(tab):
    import gradio as gr

    names = [f"{tab}_{name}" for name in CONTROLS]
    if tab in BOUND or CHECKPOINT not in COMPONENTS or any(n not in COMPONENTS for n in names):
        return
    root = gr.context.Context.root_block
    if root is None:
        return
    checkpoint, controls = COMPONENTS[CHECKPOINT], [COMPONENTS[n] for n in names]
    checkpoint.change(_update, inputs=[checkpoint, *controls], outputs=controls, queue=False, show_progress=False)
    root.load(_update, inputs=[checkpoint, *controls], outputs=controls, queue=False, show_progress=False)
    BOUND.add(tab)


# other components the Ideogram accordion reads (ui.py)
OTHERS = ("prompt", "width", "height", "seed")


def capture(component, **kwargs):
    """on_after_component: keep the components the switch and the accordion need, and bind a tab once it has them.

    "img2img_image" is the img2img picture: Forge Neo's ForgeCanvas gives that elem_id to its HTML block, and the
    picture itself is the canvas's background LogicalImage that follows it (a PIL image, or None when empty)."""
    elem_id = getattr(component, "elem_id", None) or ""
    classes = getattr(component, "elem_classes", None) or []
    if elem_id == "img2img_image":
        PENDING.add("img2img_image")
        return
    if "img2img_image" in PENDING and "logical_image_background" in (classes if isinstance(classes, list) else [classes]):
        PENDING.discard("img2img_image")
        COMPONENTS["img2img_image"] = component
        return
    tab, _, name = elem_id.partition("_")
    if tab in ("txt2img", "img2img") and name in OTHERS:
        COMPONENTS[elem_id] = component
    if elem_id == CHECKPOINT or (tab in ("txt2img", "img2img") and name in CONTROLS):
        COMPONENTS[elem_id] = component
        for t in ("txt2img", "img2img"):
            _bind(t)


def reset(*args):
    COMPONENTS.clear()
    BOUND.clear()
    PENDING.clear()
