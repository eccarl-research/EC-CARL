"""SQLite BM25 corpus and index utilities."""

from .schema import (
    CorpusChunk,
    CorpusManifest,
    EmbeddingManifest,
    IndexManifest,
    RetrievalHit,
    RetrievalRunSummary,
    SearchRequest,
)

BM25_BACKEND_ID = "sqlite-fts5-bm25-v1"
DENSE_BACKEND_ID = "e5-base-v2-faiss-ivfpq-v1"

__all__ = [
    "BM25_BACKEND_ID",
    "DENSE_BACKEND_ID",
    "CorpusChunk",
    "CorpusManifest",
    "EmbeddingManifest",
    "IndexManifest",
    "RetrievalHit",
    "RetrievalRunSummary",
    "SearchRequest",
]

