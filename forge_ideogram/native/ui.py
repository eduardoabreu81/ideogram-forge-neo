# Ideogram for Forge Neo
# The "Ideogram" accordion in txt2img and img2img: Magic Prompt (magic_prompt.py) rewrites the prompt box with the JSON
# caption, from the prompt, the size and the seed; in img2img with an Ideogram 4.6 checkpoint it writes the edit's
# instruction caption from the img2img picture (and ImageStitch's).

import random
import traceback

from . import sampling

TABS = ("txt2img", "img2img")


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


def _rewrite(tab, prompt, width, height, seed, image=None) -> str | None:
    """Magic Prompt on prompt: the caption, or None after a warning (the prompt box stays as it was)."""
    import gradio as gr
    from modules.call_queue import queue_lock

    from . import magic_prompt

    if not (prompt or "").strip():
        gr.Warning("Write a prompt first")
        return None
    seed = int(seed) if seed is not None and int(seed) >= 0 else random.randrange(2**31)
    if not hasattr(image, "convert"):  # no picture, or not a PIL one: a plain text-to-image caption
        image = None
    try:
        with queue_lock:  # the GPU is shared with generations
            engine = magic_prompt.loaded_engine()
            if engine is None:
                gr.Warning("Magic Prompt needs an Ideogram checkpoint")
                return None
            if tab == "img2img" and image is not None and getattr(engine, "ideogram_references", False):
                result = magic_prompt.edit(engine, prompt, [image.convert("RGB"), *_stitch_pictures()], seed)
            else:
                result = magic_prompt.text_to_image(engine, prompt, int(width), int(height), seed)
    except FileNotFoundError as e:  # no Magic Prompt LoRA: where to get it, until closed
        print(f"[Ideogram] {e}")
        gr.Warning(str(e), duration=None)
        return None
    except Exception as e:  # noqa: BLE001 - the prompt stays as it was
        traceback.print_exc()
        gr.Warning(f"Magic Prompt: {e}")
        return None
    print(f"[Ideogram] Magic Prompt (seed {seed}): {result[:200]}{'...' if len(result) > 200 else ''}")
    return result


def magic(tab):
    """✨: the prompt box becomes the caption; what it held is kept for ↩ and 🎲."""
    def run(prompt, width, height, seed, memory, image=None):
        import gradio as gr

        if '"bbox"' in (prompt or "") and (prompt or "").lstrip().startswith("{"):
            gr.Info("Magic Prompt writes a new caption without your boxes; ↩ Restore original brings them back")
        result = _rewrite(tab, prompt, width, height, seed, image)
        if result is None:
            return gr.update(), memory
        return result, {"original": prompt, "caption": result}

    return run


def another(tab):
    """🎲: a new caption from the same original prompt, with a new seed."""
    def run(prompt, width, height, seed, memory, image=None):
        import gradio as gr

        if not memory or not memory.get("original"):
            gr.Warning("Use ✨ Magic Prompt first")
            return gr.update(), memory
        result = _rewrite(tab, memory["original"], width, height, -1, image)
        if result is None:
            return gr.update(), memory
        return result, {**memory, "caption": result}

    return run


def restore(prompt, memory):
    """↩: the prompt as it was before Magic Prompt."""
    import gradio as gr

    if not memory or not memory.get("original"):
        gr.Warning("Nothing to restore: Magic Prompt has not rewritten this prompt")
        return gr.update()
    return memory["original"]


def build(is_img2img: bool):
    """The accordion, wired to the tab's prompt, size, seed and (img2img) picture."""
    import gradio as gr

    tab = TABS[1] if is_img2img else TABS[0]
    with gr.Accordion("Ideogram", open=False, elem_id=f"{tab}_ideogram_accordion"):
        memory = gr.State(None)  # {"original": the prompt before Magic Prompt, "caption": its last caption}
        with gr.Row():
            button = gr.Button("✨ Magic Prompt", elem_id=f"{tab}_ideogram_magic", size="sm", variant="primary")
            again = gr.Button("🎲 Another version", elem_id=f"{tab}_ideogram_magic_again", size="sm")
            back = gr.Button("↩ Restore original", elem_id=f"{tab}_ideogram_magic_restore", size="sm")
        gr.Markdown("Rewrites the prompt as Ideogram's JSON caption with its Magic Prompt LoRA, on the loaded text "
                    "encoder" + (" ; with a picture and Ideogram 4.6: an edit instruction" if is_img2img else "")
                    + ". **Another version** writes a new one from your original prompt; **Restore original** puts "
                    "it back. Draw Regional Boxes after Magic Prompt: a new caption has no boxes.")
    get = sampling.COMPONENTS.get
    inputs = [get(f"{tab}_prompt"), get(f"{tab}_width"), get(f"{tab}_height"), get(f"{tab}_seed")]
    if is_img2img:
        inputs.append(get("img2img_image"))
    if all(c is not None for c in inputs):
        wired = [*inputs[:4], memory, *inputs[4:]]
        button.click(magic(tab), inputs=wired, outputs=[inputs[0], memory], show_progress=True)
        again.click(another(tab), inputs=wired, outputs=[inputs[0], memory], show_progress=True)
        back.click(restore, inputs=[inputs[0], memory], outputs=[inputs[0]])
    else:
        button.interactive = again.interactive = back.interactive = False
    return []
