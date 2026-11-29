from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from .schema import RetrievalHit, SearchRequest


@runtime_checkable
class FullCorpusRetriever(Protocol):
    @property
    def retriever_id(self) -> str: ...

    @property
    def corpus_manifest_sha256(self) -> str: ...

    @property
    def index_manifest_sha256(self) -> str: ...

    def search(self, request: SearchRequest) -> tuple[RetrievalHit, ...]: ...


def validate_hits(
    request: SearchRequest, hits: Sequence[RetrievalHit]
) -> tuple[RetrievalHit, ...]:
    values = tuple(hits)
    if len(values) > request.top_k:
        raise ValueError("retriever returned more hits than requested")
    chunk_ids = [hit.chunk_id for hit in values]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("retrieval contains duplicate chunk ids")
    ranks = [hit.rank for hit in values]
    if ranks != list(range(1, len(values) + 1)):
        raise ValueError("retrieval ranks must be consecutive starting at one")
    for left, right in zip(values, values[1:]):
        if left.score < right.score:
            raise ValueError("retrieval scores must be non-increasing")
        if left.score == right.score and left.chunk_id > right.chunk_id:
            raise ValueError("equal-score hits must use chunk_id ascending tie-break")
    if values:
        retriever_ids = {hit.retriever_id for hit in values}
        corpus_hashes = {hit.corpus_manifest_sha256 for hit in values}
        index_hashes = {hit.index_manifest_sha256 for hit in values}
        if len(retriever_ids) != 1 or len(corpus_hashes) != 1 or len(index_hashes) != 1:
            raise ValueError("retrieval hits contain mixed provenance")
    return values
