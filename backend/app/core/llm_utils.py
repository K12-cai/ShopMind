"""LLM response helpers shared by Anthropic-compatible providers."""
from typing import Any, Iterable, List


def response_options(model: str) -> dict:
    """Keep short structured tasks within their output budget on Qwen models."""
    if model.startswith('qwen'):
        return {'extra_body': {'thinking': {'type': 'disabled'}}}
    return {}


def extract_text_content(content: Iterable[Any]) -> str:
    """Return text blocks from Anthropic-style response content."""
    texts: List[str] = []
    for block in content or []:
        if isinstance(block, str):
            texts.append(block)
            continue

        block_type = getattr(block, "type", None)
        text = getattr(block, "text", None)
        if isinstance(block, dict):
            block_type = block.get("type", block_type)
            text = block.get("text", text)

        if isinstance(text, str) and (block_type in (None, "text")):
            texts.append(text)

    return "\n".join(t for t in texts if t)
