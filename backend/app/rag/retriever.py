import re
from collections import Counter
from math import log1p
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from backend.app.core.config import settings
from backend.app.core.logger import logger
from backend.app.services.citation_service import document_key, passage_id
from backend.app.vector_store.faiss_store import FAISSIndexStore

Mode = Literal["dense", "hybrid", "reranked"]


def tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.casefold())


class DocumentRetriever:
    def __init__(self, store: FAISSIndexStore):
        self.store = store
        self.cross_encoder = self._load_cross_encoder() if settings.ENABLE_RERANKER else None
        self.bm25, self.corpus_docs, self.paper_aliases = self.build_sparse(store.vector_store)

    def _load_cross_encoder(self):
        local_path = Path(settings.LOCAL_RERANKER_MODEL)
        model_name = str(local_path) if local_path.exists() else "cross-encoder/ms-marco-MiniLM-L-6-v2"
        try:
            from sentence_transformers import CrossEncoder

            return CrossEncoder(model_name, max_length=512)
        except Exception as exc:
            logger.warning("Cross Encoder unavailable: %s", type(exc).__name__)
            return None

    @staticmethod
    def build_sparse(index):
        docs = list(index.docstore._dict.values()) if index is not None else []
        if not docs:
            return None, docs, []
        bm25 = BM25Okapi([tokens(doc.page_content) for doc in docs])
        counts = Counter(term for frequencies in bm25.doc_freqs for term in frequencies)
        bm25.idf = {term: log1p((len(docs) - count + 0.5) / (count + 0.5))
                    for term, count in counts.items()}
        names = {
            (name, doc.metadata["source"])
            for doc in docs
            for name in doc.metadata.get("aliases", [])
            if name and doc.metadata.get("source")
        }
        aliases = [(re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])",
                               0 if name == "FIRST" else re.IGNORECASE), source)
                   for name, source in sorted(names)]
        return bm25, docs, aliases

    def publish(self, chunks) -> int:
        """Prepare both indexes and persist the generation before exposing either."""
        with self.store.lock:
            index, changed = self.store.stage_update(chunks)
            if not changed:
                return 0
            sparse, docs, aliases = self.build_sparse(index)
            self.store.save_index(index=index)
            self.store.vector_store = index
            self.bm25, self.corpus_docs, self.paper_aliases = sparse, docs, aliases
            return changed

    def lexical_search(self, query: str, k: int, *, source: str | None = None) -> list[Document]:
        with self.store.lock:
            if self.bm25 is None:
                return []
            scores = self.bm25.get_scores(tokens(query))
            candidates = (i for i, doc in enumerate(self.corpus_docs)
                          if source is None or doc.metadata.get("source") == source)
            order = sorted(candidates, key=scores.__getitem__, reverse=True)
            return [self.corpus_docs[i] for i in order[:k] if scores[i] > 0]

    def retrieve(self, query: str, *, mode: Mode | None = None, k: int | None = None) -> list[Document]:
        mode = mode or ("reranked" if self.cross_encoder is not None else "hybrid")
        limit = k or settings.MAX_CONTEXT_CHUNKS
        if mode == "reranked" and self.cross_encoder is None:
            raise RuntimeError("Reranked retrieval requires a loaded cross-encoder")
        with self.store.lock:
            sources = {source for name, source in self.paper_aliases if name.search(query)}
            comparison = re.search(r"\b(?:compare|versus|vs|differ|differences?)\b", query, re.IGNORECASE)
            if mode == "hybrid" and len(sources) == 1 and not comparison:
                source = sources.pop()
                dense = [doc for doc, _ in self.store.vector_store.similarity_search_with_score(
                    query, k=settings.TOP_K_RETRIEVAL, filter={"source": source},
                    fetch_k=self.store.chunk_count(),
                )]
                sparse = self.lexical_search(query, settings.TOP_K_RETRIEVAL, source=source)
            else:
                dense = [doc for doc, _ in self.store.search_with_scores(query, k=settings.TOP_K_RETRIEVAL)]
                if mode == "dense":
                    return list({passage_id(doc): doc for doc in dense}.values())[:limit]
                sparse = self.lexical_search(query, settings.TOP_K_RETRIEVAL)

        candidates = {}
        scores = {}
        for ranking in (dense, sparse):
            seen = set()
            for rank, doc in enumerate(ranking, start=1):
                identifier = passage_id(doc)
                if identifier in seen:
                    continue
                seen.add(identifier)
                candidates[identifier] = doc
                scores[identifier] = scores.get(identifier, 0.0) + 1 / (60 + rank)

        ranked = [candidates[key] for key in sorted(scores, key=scores.get, reverse=True)]
        if mode == "reranked" and ranked:
            shortlist = ranked[:max(limit, settings.RERANK_CANDIDATES)]
            scores = self.cross_encoder.predict([[query, doc.page_content] for doc in shortlist])
            ranked = [doc for doc, _ in sorted(zip(shortlist, scores), key=lambda pair: pair[1], reverse=True)]
        if mode == "hybrid":
            counts = Counter()
            diverse, overflow = [], []
            for doc in ranked:
                key = document_key(doc)
                if counts[key] < 2:
                    diverse.append(doc)
                    counts[key] += 1
                else:
                    overflow.append(doc)
                if len(diverse) == limit:
                    return diverse
            return (diverse + overflow)[:limit]
        return ranked[:limit]
