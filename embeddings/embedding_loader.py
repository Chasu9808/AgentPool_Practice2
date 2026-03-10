from sentence_transformers import SentenceTransformer
from config.config import EMBEDDING_MODEL

def load_embeddings():
    try:
        return SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Embedding model '{EMBEDDING_MODEL}' was not found in local cache. "
            "Run once in an online environment to cache the model, then retry offline."
        ) from exc
