# llm/planner_inference.py
# ReAct Planner 전용 inference server 호출 모듈

from llm.inference_client import generate_text


def set_planner_model(model, tokenizer):
    """
    기존 직접 모델 주입 구조와의 호환성을 위한 no-op 함수.
    10단계부터 planner는 inference server를 통해 호출한다.
    """
    return None


def planner_generate(
    prompt: str,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
) -> str:
    """
    ReAct Planner 전용 generate 함수.

    temperature 파라미터는 기존 시그니처 호환성을 위해 유지한다.
    현재 inference server API는 prompt, max_new_tokens만 사용한다.
    """
    _ = temperature
    return generate_text(prompt=prompt, max_new_tokens=max_new_tokens).strip()
