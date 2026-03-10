from pydantic import BaseModel


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    answer: str


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
