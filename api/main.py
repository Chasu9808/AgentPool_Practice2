from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from agent.agent import run_langgraph_agent
from api.schemas import ChatRequest, ChatResponse, UploadResponse
from rag.indexer import index_file
from tools.doc_search import DocSearchTool

app = FastAPI(title="Agent API")
_UPLOAD_DIR = Path("data/uploads")
_ALLOWED_SUFFIXES = {".pdf", ".txt", ".docx"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    answer = run_langgraph_agent(req.query)
    return ChatResponse(answer=answer)


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in _ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="지원하지 않는 파일 형식입니다.")

    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_path = _UPLOAD_DIR / filename
    content = await file.read()
    file_path.write_bytes(content)

    chunks = index_file(file_path)
    return UploadResponse(filename=filename, chunks_indexed=chunks)


@app.post("/search", response_model=ChatResponse)
def search(req: ChatRequest) -> ChatResponse:
    answer = DocSearchTool().run(req.query)
    return ChatResponse(answer=answer)
