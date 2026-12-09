# Ideogram for Forge Neo
# The text encoder: Qwen3-VL 8B over the prompt as one user turn of its chat template, as Ideogram's pipelines build it
# (Apache-2.0). Thirteen hidden layers are tapped, the outputs of layers 0, 3, ..., 33 and 35, and laid side by side
# per token: 13 x 4096 = 53248 features, tap after tap inside each of the 4096 (the reference's permute and reshape).
# No final norm, no lm_head: Forge's Qwen3-VL 8B has both (it also writes), and its tap of the last layer comes after
# the final norm, so the norm is taken out while a prompt is encoded (ComfyUI builds this encoder with final_norm off).
#
# Each prompt is encoded on its own and never padded: the DiT reads every token at its own position, as in the
# reference (whose batches are left-padded and masked to the same effect). A JSON caption goes through caption.py
# first (key order, checks) when that setting is on.

import contextlib

import torch
from backend.args import dynamic_args
from backend.text_processing import emphasis
from backend.text_processing._comfy import INF, SDClipModel, SDTokenizer

from . import caption, settings
from .template import GENERATION, TEMPLATE, chat  # noqa: F401 - TEMPLATE re-exported

PAD = 151643  # <|endoftext|>: never part of a prompt, so Forge's end-of-text masking never cuts one
# Forge's taps are layer inputs, one past the reference's layer outputs; 36 is the last layer's output
TAP_LAYERS = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36]
HIDDEN = 4096
TEXT_DIM = HIDDEN * len(TAP_LAYERS)


@contextlib.contextmanager
def without_final_norm(transformer):
    """The language model without its final norm, for as long as this is open."""
    llama = getattr(transformer, "model", None)
    norm = getattr(llama, "norm", None)
    if norm is None:
        yield
        return
    llama.norm = None
    try:
        yield
    finally:
        llama.norm = norm


class IdeogramTextEngine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer=TAP_LAYERS, layer_idx=None, special_tokens={"pad": PAD},
                                        layer_norm_hidden_state=False, enable_attention_masks=True,
                                        return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False,
                                     pad_to_max_length=False, max_length=INF, min_length=1, pad_token=PAD)
        header = len(self.tokenizer.tokenizer.encode(GENERATION, add_special_tokens=False))
        if header != 3:
            print(f"[Ideogram] this tokenizer writes the assistant's header in {header} tokens, not 3: edits will "
                  "read the prompt cut at the wrong place")

    @property
    def emphasis(self):
        return emphasis.EmphasisNone()

    def prepare(self, line: str) -> str:
        """The prompt as the model gets it: a JSON caption in Ideogram's key order (caption.py)."""
        if settings.caption_check_enabled():
            return caption.prepare(line)
        return line

    def token_ids(self, line: str) -> list[int]:
        return self.tokenizer.tokenizer.encode(chat(self.prepare(line)), add_special_tokens=False)

    def tokenize(self, texts):
        if isinstance(texts, str):
            return len(self.token_ids(texts))
        return [self.tokenize(t) for t in texts]

    def __call__(self, texts: list[str]) -> list[torch.Tensor]:
        if any(emphasis.uses_emphasis(text) for text in texts if not caption.is_json(text)):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"
        cache, out = {}, []
        for line in texts:
            if line not in cache:
                cache[line] = self.encode(line)
            out.append(cache[line])
        return out

    def encode(self, line: str) -> torch.Tensor:
        """(T, 53248): the 13 tapped layers of every token of the chat turn."""
        pairs = [(token, 1.0) for token in self.token_ids(line)]
        with without_final_norm(self.text_encoder.transformer):
            states = self.text_encoder.encode_token_weights([pairs])[0]  # (1, 13, T, 4096), ascending layers
        return states[0].permute(1, 2, 0).reshape(states.shape[2], TEXT_DIM)
