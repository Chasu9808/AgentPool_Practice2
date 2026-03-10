# ui/gradio_ui.py
from __future__ import annotations

import base64
import os
import re
import unicodedata
from pathlib import Path

import gradio as gr
import requests

from config.paths import ASSETS_DIR

ICON_FILE = ASSETS_DIR / "agent_pool_icon.png"
DEFAULT_AGENT_API_URL = "http://localhost:8000"
ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".pdf", ".docx"}


def _img_to_data_uri(p: Path) -> str:
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _api_base_url() -> str:
    return os.getenv("AGENT_API_URL", DEFAULT_AGENT_API_URL).rstrip("/")


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\ufffd", "")
    return text.strip()


def _remove_meta_blocks(text: str) -> str:
    text = re.sub(r"\[AGENT LLM OUTPUT\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?im)^\s*(Thought|Action|Action Input)\s*:\s*.*$", "", text)
    text = re.sub(r"\bFINAL\b", "", text, flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _extract_action_input(text: str) -> str:
    match = re.search(r"Action\s*Input\s*:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return ""
    extracted = match.group(1).strip()
    extracted = re.split(r"\n\s*(Thought|Action|FINAL)\s*:", extracted, maxsplit=1, flags=re.IGNORECASE)[0]
    return extracted.strip()


def _polish_tail(text: str) -> str:
    text = text.strip()
    if not text:
        return ""

    text = text.rstrip(" \t\n,;:-")

    dangling_words = ("그리고", "또한", "즉")
    changed = True
    while changed:
        changed = False
        for word in dangling_words:
            if text.endswith(word):
                text = text[: -len(word)].rstrip(" \t\n,;:-")
                changed = True

    last_end = max(text.rfind("."), text.rfind("?"), text.rfind("!"))
    if last_end != -1 and last_end < len(text) - 1:
        text = text[: last_end + 1].strip()

    return text.strip()


def _is_natural_answer(text: str) -> bool:
    text = text.strip()
    return len(text) >= 5 and any(ch.isalnum() for ch in text)


def _postprocess_answer(answer: str) -> str:
    raw = _normalize_text(answer)
    action_input = _extract_action_input(raw)

    candidate = _polish_tail(_remove_meta_blocks(_normalize_text(action_input or raw)))
    fallback = _polish_tail(_remove_meta_blocks(raw))

    if _is_natural_answer(candidate):
        return candidate
    if _is_natural_answer(fallback):
        return fallback
    return fallback or candidate or "응답을 생성하지 못했습니다."


def _normalize_history(history) -> list[tuple[str, str]]:
    normalized: list[tuple[str, str]] = []
    for item in history or []:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            normalized.append((str(item[0]), str(item[1])))
    return normalized


def _chat_api(query: str) -> str:
    url = f"{_api_base_url()}/chat"
    response = requests.post(url, json={"query": query}, timeout=120)
    response.raise_for_status()
    data = response.json()
    return _postprocess_answer(str(data.get("answer", "")))


def _upload_api(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        return "지원하지 않는 파일 형식입니다. (txt/pdf/docx)"

    url = f"{_api_base_url()}/upload"
    with file_path.open("rb") as f:
        response = requests.post(
            url,
            files={"file": (file_path.name, f, "application/octet-stream")},
            timeout=120,
        )
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text
        return f"업로드 실패: {detail}"

    data = response.json()
    return f"업로드 성공: {data.get('filename', file_path.name)} (chunks={data.get('chunks_indexed', 0)})"


def chat_fn(message, history):
    history = _normalize_history(history)
    user_message = (message or "").strip()
    if not user_message:
        return history, history, ""

    try:
        answer = _chat_api(user_message)
    except Exception as exc:
        answer = f"요청 실패: {exc}"

    history.append((user_message, answer))
    return history, history, ""


def upload_fn(file_obj, history):
    history = _normalize_history(history)

    if file_obj is None:
        history.append(("업로드", "파일이 선택되지 않았습니다."))
        return history, history

    file_path = Path(getattr(file_obj, "name", file_obj))
    if not file_path.exists():
        history.append(("업로드", "파일 경로를 확인할 수 없습니다."))
        return history, history

    try:
        message = _upload_api(file_path)
    except Exception as exc:
        message = f"업로드 실패: {exc}"

    history.append(("업로드", message))
    return history, history


def launch_ui():
    icon_uri = _img_to_data_uri(ICON_FILE)

    with gr.Blocks() as demo:
        if icon_uri:
            gr.HTML(f"""
            <div style="display:flex; align-items:center; gap:12px; padding:8px 0;">
                <img src="{icon_uri}" style="width:56px; height:56px;" />
                <span style="font-size:1.8rem; font-weight:800;">Agent Pool(30B)</span>
            </div>
            """)
        else:
            gr.Markdown("## Agent Pool(30B)")

        chatbot = gr.Chatbot(height=480, type="tuples")
        history_state = gr.State([])

        txt = gr.Textbox(label="질문 입력")
        file_input = gr.File(label="문서 업로드 (txt/pdf/docx)", file_types=[".txt", ".pdf", ".docx"], type="filepath")
        upload_btn = gr.Button("업로드")
        clear = gr.Button("초기화")

        txt.submit(
            chat_fn,
            inputs=[txt, history_state],
            outputs=[chatbot, history_state, txt],
        )

        upload_btn.click(
            upload_fn,
            inputs=[file_input, history_state],
            outputs=[chatbot, history_state],
        )

        clear.click(lambda: ([], [], None, ""), None, [chatbot, history_state, file_input, txt])

    demo.launch(server_name="0.0.0.0", server_port=7860, debug=True)
