# Ideogram for Forge Neo
# The "Ideogram" accordion in txt2img and img2img: Magic Prompt (magic_prompt.py) rewrites the prompt box with the JSON
# caption, from the prompt, the size and the seed; in img2img with an Ideogram 4.6 checkpoint it writes the edit's
# instruction caption from the img2img picture (and ImageStitch's).

import random
import traceback

from . import sampling

TABS = ("txt2img", "img2img")


def _engine():
    from modules import shared

    engine = getattr(shared, "sd_model", None)
    return engine if getattr(engine, "is_ideogram", False) else None


def _stitch_pictures() -> list:
    """The pictures of ImageStitch's gallery, when it is enabled (best effort: its component values)."""
    gallery = sampling.COMPONENTS.get("image_stitch_gallery")
    value = getattr(gallery, "value", None) or []
    out = []
    for item in value:
        image = item[0] if isinstance(item, (list, tuple)) else item
        if hasattr(image, "convert"):
            out.append(image)
    return out


def magic(tab):
    def run(prompt, width, height, seed, image=None):
        import gradio as gr

        from . import magic_prompt

        engine = _engine()
        if engine is None:
            gr.Warning("Magic Prompt needs an Ideogram checkpoint")
            return gr.update()
        if not (prompt or "").strip():
            gr.Warning("Write a prompt first")
            return gr.update()
        seed = int(seed) if seed is not None and int(seed) >= 0 else random.randrange(2**31)
        try:
            if tab == "img2img" and image is not None and getattr(engine, "ideogram_references", False):
                result = magic_prompt.edit(engine, prompt, [image.convert("RGB"), *_stitch_pictures()], seed)
            else:
                result = magic_prompt.text_to_image(engine, prompt, int(width), int(height), seed)
        except Exception as e:  # noqa: BLE001 - the prompt stays as it was
            traceback.print_exc()
            gr.Warning(f"Magic Prompt: {e}")
            return gr.update()
        print(f"[Ideogram] Magic Prompt (seed {seed}): {result[:200]}{'...' if len(result) > 200 else ''}")
        return result

    return run


def build(is_img2img: bool):
    """The accordion, wired to the tab's prompt, size, seed and (img2img) picture."""
    import gradio as gr

    tab = TABS[1] if is_img2img else TABS[0]
    with gr.Accordion("Ideogram", open=False, elem_id=f"{tab}_ideogram_accordion"):
        with gr.Row():
            button = gr.Button("✨ Magic Prompt", elem_id=f"{tab}_ideogram_magic", size="sm")
            gr.Markdown("Rewrites the prompt as Ideogram's JSON caption with its Magic Prompt LoRA, on the loaded text "
                        "encoder" + (" ; with a picture and Ideogram 4.6: an edit instruction" if is_img2img else ""))
    get = sampling.COMPONENTS.get
    inputs = [get(f"{tab}_prompt"), get(f"{tab}_width"), get(f"{tab}_height"), get(f"{tab}_seed")]
    if is_img2img:
        inputs.append(get("img2img_image"))
    if all(c is not None for c in inputs):
        button.click(magic(tab), inputs=inputs, outputs=[inputs[0]], show_progress=True)
    else:
        button.interactive = False
    return []
