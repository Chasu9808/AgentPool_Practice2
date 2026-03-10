from pydantic import BaseModel


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    answer: str


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int


class SearchRequest(BaseModel):
    query: str
    k: int = 4


class SearchResult(BaseModel):
    text: str
    source: str


class SearchResponse(BaseModel):
    results: list[SearchResult]
