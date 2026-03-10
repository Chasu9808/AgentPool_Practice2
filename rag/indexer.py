from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from embeddings.embedding_loader import load_embeddings
from rag.chunking import split_documents
from rag.loaders import load_documents
from rag.settings import CHROMA_DIR, UPLOAD_DIR

_ALLOWED_SUFFIXES = {".pdf", ".txt", ".docx"}


class _SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model):
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts)
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(text)
        return vector.tolist()


def load_file(file_path: str | Path) -> list[Document]:
    return load_documents([file_path])


def _build_vectorstore() -> Chroma:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = _SentenceTransformerEmbeddings(load_embeddings())
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )


def index_file(file_path: str | Path) -> int:
    file_path = Path(file_path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.suffix.lower() not in _ALLOWED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {file_path}")

    documents = load_file(file_path)
    chunks = split_documents(documents)

    if not chunks:
        return 0

    vectorstore = _build_vectorstore()
    vectorstore.add_documents(chunks)

    if hasattr(vectorstore, "persist"):
        vectorstore.persist()

    return len(chunks)


def index_directory(upload_dir: str | Path = UPLOAD_DIR) -> int:
    upload_path = Path(upload_dir)
    if not upload_path.exists() or not upload_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {upload_path}")

    total_chunks = 0
    for file_path in sorted(upload_path.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in _ALLOWED_SUFFIXES:
            continue
        total_chunks += index_file(file_path)

    return total_chunks
