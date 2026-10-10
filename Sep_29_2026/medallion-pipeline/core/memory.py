"""Persistent document storage without embedding models or semantic search."""

import chromadb

from core.config import CHROMA_DIR


def get_chroma_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(name: str = "idamp_memory"):
    return get_chroma_client().get_or_create_collection(
        name=name, embedding_function=None
    )


def store_document(doc_id: str, text: str, metadata: dict | None = None) -> None:
    """Upsert with a required placeholder vector, never a computed embedding."""
    try:
        arguments = {
            "ids": [doc_id],
            "documents": [text],
            "embeddings": [[0.0]],
        }
        if metadata:
            arguments["metadatas"] = [metadata]
        get_collection().upsert(**arguments)
    except Exception:
        return None


def query_memory(query_text: str, n_results: int = 5) -> list[dict]:
    """Return stored documents; query_text is unused without semantic search."""
    try:
        if n_results <= 0:
            return []
        result = get_collection().get(
            limit=n_results, include=["documents", "metadatas"]
        )
        ids = result["ids"]
        documents = result["documents"] or [None] * len(ids)
        metadatas = result["metadatas"] or [None] * len(ids)
        return [
            {"id": doc_id, "document": document, "metadata": metadata or {}}
            for doc_id, document, metadata in zip(ids, documents, metadatas)
        ]
    except Exception:
        return []