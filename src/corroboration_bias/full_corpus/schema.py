from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, fields
from typing import Mapping


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty")


def _sha256(value: str, name: str) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")


def _from_record(cls: type, record: Mapping[str, object], **conversions: object):
    expected = {field.name for field in fields(cls)}
    unknown = sorted(set(record) - expected)
    missing = sorted(expected - set(record))
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"missing {cls.__name__} fields: {', '.join(missing)}")
    values = dict(record)
    for key, converter in conversions.items():
        values[key] = converter(values[key])
    return cls(**values)


@dataclass(frozen=True)
class CorpusChunk:
    chunk_id: str
    source_id: str
    title: str
    text: str

    def __post_init__(self) -> None:
        for value, name in (
            (self.chunk_id, "chunk_id"),
            (self.source_id, "source_id"),
            (self.title, "title"),
            (self.text, "text"),
        ):
            _nonempty(value, name)

    def to_record(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "CorpusChunk":
        return _from_record(cls, record)


@dataclass(frozen=True)
class SearchRequest:
    query: str
    top_k: int
    filters: Mapping[str, str] | tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _nonempty(self.query, "query")
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        source = self.filters.items() if isinstance(self.filters, Mapping) else self.filters
        normalized = tuple(sorted((str(key), str(value)) for key, value in source))
        if any(not key.strip() or not value.strip() for key, value in normalized):
            raise ValueError("filters must contain nonempty string pairs")
        object.__setattr__(self, "filters", normalized)

    def to_record(self) -> dict[str, object]:
        return {"query": self.query, "top_k": self.top_k, "filters": dict(self.filters)}

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "SearchRequest":
        return _from_record(cls, record)


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: str
    title: str
    text: str
    score: float
    rank: int
    retriever_id: str
    corpus_manifest_sha256: str
    index_manifest_sha256: str

    def __post_init__(self) -> None:
        for value, name in (
            (self.chunk_id, "chunk_id"),
            (self.title, "title"),
            (self.text, "text"),
            (self.retriever_id, "retriever_id"),
        ):
            _nonempty(value, name)
        if self.rank < 1:
            raise ValueError("rank must be positive")
        if not math.isfinite(float(self.score)):
            raise ValueError("score must be finite")
        _sha256(self.corpus_manifest_sha256, "corpus_manifest_sha256")
        _sha256(self.index_manifest_sha256, "index_manifest_sha256")

    def to_record(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "RetrievalHit":
        return _from_record(cls, record)


@dataclass(frozen=True)
class CorpusManifest:
    schema_version: int
    corpus_id: str
    source_filename: str
    source_sha256: str
    source_format: str
    chunk_id_prefix: str
    passage_count: int
    title_count: int
    shard_rows: int
    shards: tuple[Mapping[str, object], ...]
    created_at_utc: str
    title_inventory_path: str | None = None
    title_inventory_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported corpus manifest schema_version")
        for value, name in (
            (self.corpus_id, "corpus_id"),
            (self.source_filename, "source_filename"),
            (self.source_format, "source_format"),
            (self.chunk_id_prefix, "chunk_id_prefix"),
            (self.created_at_utc, "created_at_utc"),
        ):
            _nonempty(value, name)
        _sha256(self.source_sha256, "source_sha256")
        if self.passage_count < 1 or self.title_count < 1 or self.shard_rows < 1:
            raise ValueError("corpus counts and shard_rows must be positive")
        if not self.shards:
            raise ValueError("corpus manifest must contain shards")
        if (self.title_inventory_path is None) != (
            self.title_inventory_sha256 is None
        ):
            raise ValueError("title inventory path and hash must be set together")
        if self.title_inventory_path is not None:
            _nonempty(self.title_inventory_path, "title_inventory_path")
            _sha256(self.title_inventory_sha256 or "", "title_inventory_sha256")

    def to_record(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "CorpusManifest":
        return _from_record(cls, record, shards=tuple)


@dataclass(frozen=True)
class EmbeddingManifest:
    schema_version: int
    corpus_manifest_sha256: str
    model_repo_id: str
    model_revision: str
    model_content_sha256: str
    dimension: int
    dtype: str
    passage_count: int
    shards: tuple[Mapping[str, object], ...]
    created_at_utc: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported embedding manifest schema_version")
        _sha256(self.corpus_manifest_sha256, "corpus_manifest_sha256")
        _sha256(self.model_content_sha256, "model_content_sha256")
        for value, name in (
            (self.model_repo_id, "model_repo_id"),
            (self.model_revision, "model_revision"),
            (self.dtype, "dtype"),
            (self.created_at_utc, "created_at_utc"),
        ):
            _nonempty(value, name)
        if self.dimension < 1 or self.passage_count < 1 or not self.shards:
            raise ValueError("embedding dimension, count, and shards must be positive")

    def to_record(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "EmbeddingManifest":
        return _from_record(cls, record, shards=tuple)


@dataclass(frozen=True)
class IndexManifest:
    schema_version: int
    backend_id: str
    backend_version: str
    corpus_manifest_sha256: str
    parameters: Mapping[str, object]
    artifact_files: tuple[Mapping[str, object], ...]
    created_at_utc: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported index manifest schema_version")
        for value, name in (
            (self.backend_id, "backend_id"),
            (self.backend_version, "backend_version"),
            (self.created_at_utc, "created_at_utc"),
        ):
            _nonempty(value, name)
        _sha256(self.corpus_manifest_sha256, "corpus_manifest_sha256")
        if not self.artifact_files:
            raise ValueError("index manifest must contain artifact files")

    def to_record(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "IndexManifest":
        return _from_record(cls, record, artifact_files=tuple)


@dataclass(frozen=True)
class RetrievalRunSummary:
    requested: int
    completed: int
    skipped: int
    failed: int
    observation_sha256: str

    def __post_init__(self) -> None:
        if min(self.requested, self.completed, self.skipped, self.failed) < 0:
            raise ValueError("retrieval run counts must be nonnegative")
        _sha256(self.observation_sha256, "observation_sha256")

    def to_record(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "RetrievalRunSummary":
        return _from_record(cls, record)
