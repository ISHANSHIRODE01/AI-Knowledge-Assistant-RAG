"""
FAISS vector store wrapper.

Why this file was missing
------------------------
`.gitignore` contained a bare `vector_store/` entry, intended to exclude the
*built index artifacts* at the repository root. Because a bare pattern matches
at any depth, it also silently excluded this **source package** at
`backend/app/vector_store/`. The module was imported by `main.py`,
`pipeline.py`, `retriever.py`, and `query_rag.py`, so a fresh clone of the
repository raised `ModuleNotFoundError` on startup — the application could not
run for anyone who cloned it.

The .gitignore entry is now anchored (`/vector_store/`) so it only matches the
root-level artifact directory.

Responsibilities
----------------
Owns the embedding model and the FAISS index, and exposes the narrow surface
the rest of the app depends on:

    initialize_empty_store()      create an empty index
    create_from_chunks(chunks)    build an index from LangChain Documents
    load_index(path)              load a persisted index
    save_index(path)              persist the current index
    search(query, k)              similarity search -> list[Document]
    search_with_scores(query, k)  similarity search -> list[(Document, score)]

`self.vector_store` is the raw LangChain FAISS object, exposed because
`retriever.py` reaches into `.docstore._dict` to build the BM25 corpus and
`ingest.py` calls `.add_documents()`.
"""

from __future__ import annotations

import os
from threading import RLock
from typing import Any, Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from backend.app.core.config import settings
from backend.app.core.logger import logger
from backend.app.rag.embeddings import get_embedding_model


class FAISSIndexStore:
    """Thin wrapper around a LangChain FAISS index with explicit lifecycle."""

    def __init__(self, embedding_provider: str = "huggingface"):
        self.lock = RLock()
        self.embedding_provider = embedding_provider
        logger.info("Initialising embedding model (provider=%s)", embedding_provider)
        self.embeddings = get_embedding_model(embedding_provider)
        self.vector_store: FAISS | None = None

    # --- lifecycle --------------------------------------------------------

    def initialize_empty_store(self) -> FAISS:
        """Create an empty index.

        FAISS.from_texts rejects an empty list, so a single placeholder chunk is
        inserted and then deleted, which leaves a correctly-dimensioned empty
        index. This keeps the app bootable before any document is ingested.
        """
        placeholder = "__init__"
        self.vector_store = FAISS.from_texts(
            [placeholder],
            self.embeddings,
            metadatas=[{"source": "__placeholder__", "title": "__placeholder__"}],
        )
        try:
            ids = list(self.vector_store.docstore._dict.keys())
            if ids:
                self.vector_store.delete(ids)
        except Exception as exc:  # non-fatal: a stray chunk is filtered at query time
            logger.warning("Could not remove placeholder chunk: %s", exc)

        logger.info("Initialised empty FAISS index")
        return self.vector_store

    def create_from_chunks(self, chunks: Sequence[Document]) -> FAISS:
        """Build a fresh index from pre-chunked documents."""
        if not chunks:
            raise ValueError("create_from_chunks called with no chunks")

        logger.info("Building FAISS index from %d chunks", len(chunks))
        self.vector_store = FAISS.from_documents(list(chunks), self.embeddings)
        return self.vector_store

    def load_index(self, path: str | None = None) -> FAISS:
        """Load a persisted index from disk."""
        path = path or settings.FAISS_INDEX_PATH
        if not os.path.exists(os.path.join(path, "index.faiss")):
            raise FileNotFoundError(f"no FAISS index at {path}")

        # allow_dangerous_deserialization is required by LangChain for the
        # pickled docstore. Safe here: the index is built by this project's own
        # scripts, never loaded from an untrusted source.
        self.vector_store = FAISS.load_local(
            path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        n = len(self.vector_store.docstore._dict)
        logger.info("Loaded FAISS index from %s (%d chunks)", path, n)
        return self.vector_store

    def save_index(self, path: str | None = None) -> str:
        """Persist the current index to disk."""
        if self.vector_store is None:
            raise RuntimeError("save_index called before an index was created")

        path = path or settings.FAISS_INDEX_PATH
        os.makedirs(path, exist_ok=True)
        self.vector_store.save_local(path)
        logger.info("Saved FAISS index to %s", path)
        return path

    # --- retrieval --------------------------------------------------------

    def search(self, query: str, k: int | None = None) -> list[Document]:
        """Dense similarity search. Returns [] when the index is empty."""
        if self.vector_store is None:
            logger.warning("search called before index initialisation")
            return []
        k = k or settings.TOP_K_RETRIEVAL
        try:
            return self.vector_store.similarity_search(query, k=k)
        except Exception as exc:
            logger.error("similarity_search failed: %s", exc)
            return []

    def search_with_scores(
        self, query: str, k: int | None = None
    ) -> list[tuple[Document, float]]:
        """Dense similarity search returning (document, distance) pairs.

        Note: FAISS returns L2 *distance* — lower is more similar. Callers that
        want a similarity should convert rather than sort ascending by mistake.
        """
        if self.vector_store is None:
            logger.warning("search_with_scores called before index initialisation")
            return []
        k = k or settings.TOP_K_RETRIEVAL
        try:
            return self.vector_store.similarity_search_with_score(query, k=k)
        except Exception as exc:
            logger.error("similarity_search_with_score failed: %s", exc)
            return []

    # --- introspection ----------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self.vector_store is not None and self.vector_store.index.ntotal > 0

    def chunk_count(self) -> int:
        if self.vector_store is None:
            return 0
        return len(self.vector_store.docstore._dict)

    def stats(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "chunks": self.chunk_count(),
            "embedding_model": settings.EMBEDDING_MODEL_NAME,
            "index_path": settings.FAISS_INDEX_PATH,
        }
