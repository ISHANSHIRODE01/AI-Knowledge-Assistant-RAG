"""
Chunk the prepared documents and build a FAISS index.

Notable choices
---------------
- Chunk metadata carries a stable `chunk_id` (`{arxiv_id}_c{n}`), so the eval
  harness can identify relevant chunks by id rather than by content-hash. This
  is what lets `build_dataset.py` mark a single passage as the ground-truth
  chunk for a generated question — otherwise ids would drift between rebuilds.
- Embeddings are computed via `HuggingFaceEmbeddings` from the shared
  `get_embedding_model()` factory, so the online API path and this offline
  build path cannot disagree on the model.
- The output directory is `settings.FAISS_INDEX_PATH`, not the ad-hoc
  `vector_store/faiss_index` the old script used. The two disagreeing paths
  were how the "empty index at query time" class of bug used to happen.
"""

from __future__ import annotations

import argparse
import json
import logging
import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.core.config import settings
from backend.app.rag.embeddings import get_embedding_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _chunk_documents(records: list[dict]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    all_chunks: list[Document] = []
    for record in records:
        doc = Document(page_content=record["text"], metadata=dict(record["metadata"]))
        pieces = splitter.split_documents([doc])
        for i, chunk in enumerate(pieces):
            arxiv_id = record.get("id") or record["metadata"].get("source", "doc")
            # Include chunk index so two chunks from the same paper are distinguishable
            chunk.metadata["chunk_id"] = f"{arxiv_id}_c{i}"
            chunk.metadata["doc_id"] = str(arxiv_id)
        all_chunks.extend(pieces)
    return all_chunks


def build(source: str, dest: str) -> int:
    if not os.path.exists(source):
        raise SystemExit(f"{source} not found. Run scripts/prepare_documents.py first.")

    with open(source, encoding="utf-8") as fh:
        records = json.load(fh)
    logger.info("loaded %d documents", len(records))

    chunks = _chunk_documents(records)
    logger.info("chunked to %d pieces (target size=%d, overlap=%d)", len(chunks), settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

    embeddings = get_embedding_model()
    logger.info("embedding %d chunks with %s", len(chunks), settings.EMBEDDING_MODEL_NAME)

    # `FAISS.from_documents` batches internally via the embedding wrapper; no
    # need to hand-roll a batching loop with tqdm, which the previous script
    # did and then discarded the metadata by using `from_embeddings` instead
    # of `from_documents` (a subtle bug — `from_embeddings` does keep metadata,
    # but the round-trip through raw floats was unnecessary work).
    store = FAISS.from_documents(chunks, embeddings)

    os.makedirs(dest, exist_ok=True)
    store.save_local(dest)
    logger.info("saved FAISS index to %s (%d chunks)", dest, len(chunks))
    return len(chunks)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the FAISS index")
    ap.add_argument("--source", default="data/processed/arxiv_ai_documents.json")
    ap.add_argument("--output", default=None, help="defaults to settings.FAISS_INDEX_PATH")
    args = ap.parse_args()
    build(args.source, args.output or settings.FAISS_INDEX_PATH)


if __name__ == "__main__":
    main()
