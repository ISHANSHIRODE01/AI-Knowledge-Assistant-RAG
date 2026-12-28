import os
from typing import List
from langchain_core.documents import Document
from backend.app.vector_store.faiss_store import FAISSIndexStore
from backend.app.core.config import settings
from backend.app.core.logger import logger
from rank_bm25 import BM25Okapi


class DocumentRetriever:
    """
    Production Retrieval Engine

    Features
    - Multi Query Retrieval
    - Hybrid Search (FAISS + BM25)
    - Cross Encoder Re-ranking
    - Paper-level Deduplication
    """

    def __init__(self, store: FAISSIndexStore, llm=None):

        self.store = store
        self.llm = llm

        self.bm25 = None
        self.corpus_docs = []

        self.cross_encoder = self._load_cross_encoder() if settings.ENABLE_RERANKER else None
        self._initialize_bm25()

    def _load_cross_encoder(self):
        logger.info("Loading Cross Encoder Reranker")

        model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        local_path = os.path.join(os.getcwd(), settings.LOCAL_RERANKER_MODEL)
        if os.path.exists(local_path):
            model_name = local_path

        try:
            from sentence_transformers import CrossEncoder

            return CrossEncoder(
                model_name,
                max_length=512
            )
        except Exception as e:
            logger.warning(f"Cross Encoder unavailable: {e}")
            return None

    def _initialize_bm25(self):
        self.bm25 = None
        self.corpus_docs = []

        if not self.store.vector_store:
            return

        self.corpus_docs = list(self.store.vector_store.docstore._dict.values())

        if not self.corpus_docs:
            return

        logger.info(f"Building BM25 index for {len(self.corpus_docs)} chunks")

        tokenized = [
            doc.page_content.lower().split()
            for doc in self.corpus_docs
        ]

        self.bm25 = BM25Okapi(tokenized)

    def _deduplicate(self, docs: List[Document]) -> List[Document]:
        """Chunk-level deduplication to allow multiple parts of the same paper."""
        seen_chunks = set()
        unique = []

        for doc in docs:
            title = doc.metadata.get("title", "unknown")
            snippet = doc.page_content[:100].strip().lower()
            chunk_key = (title, snippet)

            if chunk_key not in seen_chunks:
                seen_chunks.add(chunk_key)
                unique.append(doc)

        return unique

    def _generate_search_queries(self, query: str):

        if not self.llm:
            return [query]

        prompt = f"""
Generate 3 alternative search queries for the following research question.

Question:
{query}

Return each query on a new line.
"""

        try:

            response = self.llm.invoke(prompt)

            queries = [
                q.strip("- ").strip()
                for q in response.content.split("\n")
                if q.strip()
            ]

            queries.insert(0, query)

            return queries[:4]

        except Exception:
            return [query]

    def retrieve(self, query: str) -> List[Document]:
        # 6. Improved Query Expansion
        expanded_query = f"{query} definition explanation concept research overview"
        
        # Use existing LLM queries if available, otherwise use basic expansion
        llm_queries = self._generate_search_queries(query)
        queries = list(set([query, expanded_query] + llm_queries))

        all_docs = []
        seen_content = set()

        for q in queries:
            # 1. Increased Retrieval Depth (k=40)
            dense_results = self.store.search_with_scores(q, k=settings.TOP_K_RETRIEVAL)
            dense_docs = [doc for doc, _ in dense_results]

            sparse_docs = []
            if self.bm25:
                tokens = q.lower().split()
                scores = self.bm25.get_scores(tokens)
                top_ids = sorted(
                    range(len(scores)),
                    key=lambda i: scores[i],
                    reverse=True
                )[:settings.TOP_K_RETRIEVAL]

                sparse_docs = [
                    self.corpus_docs[i]
                    for i in top_ids
                    if scores[i] > 0
                ]

            for doc in dense_docs + sparse_docs:
                if doc.page_content not in seen_content:
                    seen_content.add(doc.page_content)
                    all_docs.append(doc)

        if not all_docs:
            return []

        # 8. Cross-Encoder Reranking (Top N Chunks)
        if self.cross_encoder:
            pairs = [[query, d.page_content] for d in all_docs]
            scores = self.cross_encoder.predict(pairs)
            ranked = sorted(
                zip(all_docs, scores),
                key=lambda x: x[1],
                reverse=True
            )
            all_docs = [d for d, _ in ranked]

        # 2. Chunk-level deduplication (replaces paper-level)
        unique_docs = self._deduplicate(all_docs)

        # 3. Increased Context Size (MAX_CONTEXT_CHUNKS=6)
        return unique_docs[: settings.MAX_CONTEXT_CHUNKS]
