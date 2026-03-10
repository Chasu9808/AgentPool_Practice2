from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document


def _load_single_file(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()
    if suffix == ".txt":
        return TextLoader(str(file_path), encoding="utf-8").load()
    if suffix == ".docx":
        return UnstructuredWordDocumentLoader(str(file_path)).load()

    raise ValueError(f"Unsupported file type: {file_path}")


def load_documents(paths: list[str | Path]) -> list[Document]:
    docs: list[Document] = []
    for raw_path in paths:
        file_path = Path(raw_path)
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")
        docs.extend(_load_single_file(file_path))
    return docs
