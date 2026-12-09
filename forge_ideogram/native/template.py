# Ideogram for Forge Neo
# The chat turn the text encoder reads a prompt in (Ideogram's pipelines), without Forge: the text engine, regional
# LoRA and the tests share it.

TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
GENERATION = "<|im_start|>assistant\n"


def chat(line: str) -> str:
    """A prompt as the chat turn the model reads. A prompt that already is a chat turn goes in as written, up to the
    assistant's header, which every prompt ends with (the DiT drops it for an edit)."""
    line = line.strip()
    if not line.startswith("<|im_start|>"):
        return TEMPLATE.format(line)
    if line.endswith(GENERATION.rstrip()):
        return line + "\n"
    return line + "\n" + GENERATION
