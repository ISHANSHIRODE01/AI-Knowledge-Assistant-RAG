"""FAISS storage with immutable on-disk generations and legacy index reads."""

from __future__ import annotations

import os
import re
import shutil
from collections import defaultdict
from copy import copy
from pathlib import Path
from uuid import uuid4
from threading import RLock
from typing import Any, Sequence

from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.faiss import dependable_faiss_import
from langchain_core.documents import Document

from backend.app.core.config import settings
from backend.app.core.logger import logger
from backend.app.rag.embeddings import get_embedding_model
from backend.app.services.citation_service import document_key, passage_id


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

    @staticmethod
    def active_directory(path: str | Path) -> Path:
        root = Path(path)
        pointer = root / "CURRENT"
        if not pointer.exists():
            return root
        generation = pointer.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{32}", generation):
            raise ValueError("Invalid index generation pointer")
        return root / "generations" / generation

    def load_index(self, path: str | None = None) -> FAISS:
        directory = self.active_directory(path or settings.FAISS_INDEX_PATH)
        self.vector_store = FAISS.load_local(
            str(directory), self.embeddings, allow_dangerous_deserialization=True
        )
        logger.info("Loaded FAISS index from %s (%d chunks)", directory, self.chunk_count())
        return self.vector_store

    def stage_update(self, chunks: Sequence[Document]) -> tuple[FAISS, int]:
        """Clone the live index and replace only documents whose passages changed."""
        incoming = defaultdict(dict)
        for doc in chunks:
            incoming[document_key(doc)][passage_id(doc)] = doc

        current = self.vector_store
        existing = defaultdict(dict)
        if current is not None:
            for key, doc in current.docstore._dict.items():
                existing[document_key(doc)][key] = passage_id(doc)

        matches = {
            key: docs for key, docs in incoming.items()
            if set(docs) != set(existing[key].values()) or len(docs) != len(existing[key])
        }
        if not matches:
            return current, 0

        additions = [doc for docs in matches.values() for doc in docs.values()]
        ids = [passage_id(doc) for doc in additions]
        if current is None:
            return FAISS.from_documents(additions, self.embeddings, ids=ids), len(ids)

        new_index = copy(current)
        new_index.index = dependable_faiss_import().clone_index(current.index)
        new_index.docstore = InMemoryDocstore(current.docstore._dict.copy())
        new_index.index_to_docstore_id = current.index_to_docstore_id.copy()
        removed = [index_id for key in matches for index_id in existing[key]]
        if removed:
            new_index.delete(removed)
        new_index.add_documents(additions, ids=ids)
        return new_index, len(ids)

    def save_index(self, path: str | None = None, *, index: FAISS | None = None) -> str:
        """Publish both FAISS files by replacing a single generation pointer."""
        index = index if index is not None else self.vector_store
        if index is None:
            raise RuntimeError("save_index called before an index was created")
        root = Path(path or settings.FAISS_INDEX_PATH)
        generation = uuid4().hex
        directory = root / "generations" / generation
        directory.mkdir(parents=True)
        pending_pointer = root / f".CURRENT-{generation}"
        try:
            index.save_local(str(directory))
            for filename in ("index.faiss", "index.pkl"):
                with (directory / filename).open("r+b") as file:
                    os.fsync(file.fileno())
            with pending_pointer.open("w", encoding="ascii") as file:
                file.write(generation + "\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(pending_pointer, root / "CURRENT")
        except Exception:
            pending_pointer.unlink(missing_ok=True)
            shutil.rmtree(directory, ignore_errors=True)
            raise
        logger.info("Published FAISS generation %s", generation)
        return str(root)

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
