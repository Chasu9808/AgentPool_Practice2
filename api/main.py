from fastapi import FastAPI

from agent.agent import run_langgraph_agent
from api.schemas import ChatRequest, ChatResponse

app = FastAPI(title="Agent API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    answer = run_langgraph_agent(req.query)
    return ChatResponse(answer=answer)
