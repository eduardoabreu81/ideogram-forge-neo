# Ideogram for Forge Neo
# Magic Prompt over Forge's API (Forge started with --api): POST /ideogram/v1/magic-prompt
#   {"prompt": "...", "width": 1024, "height": 1024, "seed": -1, "images": ["<base64 PNG>", ...]}
# -> {"caption": "<JSON caption>", "seed": 123}. With images and an Ideogram 4.6 checkpoint it writes the edit's
# instruction caption (the first image is the one edited); otherwise the text-to-image caption for width x height.
# The selected checkpoint must be Ideogram's (loaded here when Forge has not loaded it yet); the call waits for Forge's queue like a generation.

import base64
import io
import random

ROUTE = "/ideogram/v1/magic-prompt"


def _picture(data: str):
    from PIL import Image

    if "," in data[:100]:
        data = data.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def register(demo, app) -> None:
    from fastapi import HTTPException
    from pydantic import BaseModel

    class MagicPromptRequest(BaseModel):
        prompt: str
        width: int | None = None
        height: int | None = None
        seed: int = -1
        images: list[str] = []

    def magic_prompt(request: MagicPromptRequest):
        from modules.call_queue import queue_lock

        from . import magic_prompt as mp

        seed = request.seed if request.seed >= 0 else random.randrange(2**31)
        with queue_lock:
            engine = mp.loaded_engine()
            if engine is None:
                raise HTTPException(status_code=409, detail="the selected checkpoint is not Ideogram")
            try:
                if request.images and getattr(engine, "ideogram_references", False):
                    caption = mp.edit(engine, request.prompt, [_picture(i) for i in request.images], seed)
                else:
                    caption = mp.text_to_image(engine, request.prompt, request.width, request.height, seed)
            except FileNotFoundError as e:
                raise HTTPException(status_code=404, detail=str(e)) from e
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e)) from e
        return {"caption": caption, "seed": seed}

    app.add_api_route(ROUTE, magic_prompt, methods=["POST"])
