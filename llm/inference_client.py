import os

import requests


INFERENCE_SERVER_URL = os.getenv("INFERENCE_SERVER_URL", "http://127.0.0.1:9000")
GENERATE_ENDPOINT = f"{INFERENCE_SERVER_URL.rstrip('/')}/generate"
REQUEST_TIMEOUT_SECONDS = 120


def generate_text(prompt: str, max_new_tokens: int) -> str:
    payload = {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
    }

    try:
        response = requests.post(
            GENERATE_ENDPOINT,
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Inference server request failed: {exc}") from exc

    data = response.json()
    text = data.get("text")
    if not isinstance(text, str):
        raise RuntimeError("Inference server response missing 'text'.")
    return text
