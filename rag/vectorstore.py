from pathlib import Path
from typing import Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from config.config import EMBEDDING_MODEL
from rag.settings import CHROMA_DIR


def _get_embedding_function() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_vectorstore(
    documents: Optional[list[Document]] = None,
    persist_directory: str | Path = CHROMA_DIR,
) -> Chroma:
    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)

    embedding_fn = _get_embedding_function()

    if documents is not None:
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embedding_fn,
            persist_directory=str(persist_path),
        )
        # Backward compatibility for environments that still require explicit persist.
        if hasattr(vectorstore, "persist"):
            vectorstore.persist()
        return vectorstore

    return Chroma(
        persist_directory=str(persist_path),
        embedding_function=embedding_fn,
    )


def query_top_k(query: str, k: int = 4) -> list[Document]:
    vectorstore = get_vectorstore()
    return vectorstore.similarity_search(query, k=k)
