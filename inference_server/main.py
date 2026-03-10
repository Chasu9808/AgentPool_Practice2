from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config.config import MAX_NEW_TOKENS
from llm.model_loader import load_hf_model


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=MAX_NEW_TOKENS, ge=1, le=2048)


class GenerateResponse(BaseModel):
    text: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    tokenizer, model = load_hf_model()
    model.eval()
    app.state.tokenizer = tokenizer
    app.state.model = model
    yield


app = FastAPI(
    title="LLM Inference Server",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest) -> GenerateResponse:
    tokenizer = getattr(app.state, "tokenizer", None)
    model = getattr(app.state, "model", None)

    if tokenizer is None or model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    inputs = tokenizer(request.prompt, return_tensors="pt")
    model_device = next(model.parameters()).device
    inputs = {key: value.to(model_device) for key, value in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=request.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    generated_text = decoded[len(request.prompt):].strip() if decoded.startswith(request.prompt) else decoded.strip()
    return GenerateResponse(text=generated_text)
