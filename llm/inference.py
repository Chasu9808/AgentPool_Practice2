import unicodedata

from config.config import MAX_NEW_TOKENS
from llm.inference_client import generate_text


def _clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    cleaned = []
    for ch in text:
        if ch == "\ufffd":
            continue
        if ch == "\n" or ch.isprintable():
            cleaned.append(ch)
    return "".join(cleaned)


def llm_chat(prompt: str, max_new_tokens: int | None = None) -> str:
    """
    prompt -> reply
    max_new_tokens 를 주면 그 값 사용, 아니면 config 의 MAX_NEW_TOKENS 사용.
    """
    new_tokens = max_new_tokens if max_new_tokens is not None else MAX_NEW_TOKENS
    reply = generate_text(prompt=prompt, max_new_tokens=new_tokens)
    return _clean_text(reply).strip()
