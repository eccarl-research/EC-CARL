from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml

from . import BM25_BACKEND_ID, DENSE_BACKEND_ID


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class CorpusConfig:
    corpus_id: str
    source_path: Path
    format: str
    chunk_id_prefix: str
    artifact_dir: Path
    shard_rows: int
    expected_source_sha256: str | None

    @property
    def manifest_path(self) -> Path:
        return self.artifact_dir / "corpus_manifest.json"

    @property
    def shards_dir(self) -> Path:
        return self.artifact_dir / "shards"

    @property
    def staging_dir(self) -> Path:
        return self.artifact_dir.with_name(f".{self.artifact_dir.name}.staging")


@dataclass(frozen=True)
class Bm25Config:
    backend_id: str
    index_dir: Path
    title_weight: float
    text_weight: float
    batch_size: int


@dataclass(frozen=True)
class DenseConfig:
    backend_id: str
    index_dir: Path
    embedding_dir: Path
    model_repo_id: str
    model_revision: str | None
    model_path: Path
    model_content_sha256: str | None
    dimension: int
    dtype: str
    embedding_shard_rows: int
    batch_size: int
    nlist: int
    pq_m: int
    pq_nbits: int
    nprobe: int
    train_sample_size: int
    rerank_k: int
    seed: int
    build_threads: int


@dataclass(frozen=True)
class DatasetInputConfig:
    name: str
    path: Path
    format: str
    sha256: str | None


@dataclass(frozen=True)
class Bm25CorpusConfig:
    corpus: CorpusConfig
    bm25: Bm25Config


@dataclass(frozen=True)
class FullCorpusConfig:
    schema_version: int
    corpus: CorpusConfig
    bm25: Bm25Config
    dense: DenseConfig
    datasets: dict[str, DatasetInputConfig]
    top_ks: tuple[int, ...]
    output_dir: Path


_ROOT_KEYS = {"schema_version", "corpus", "bm25", "dense", "datasets", "top_ks", "output_dir"}
_CORPUS_KEYS = {
    "corpus_id", "source_path", "format", "chunk_id_prefix", "artifact_dir",
    "shard_rows", "expected_source_sha256",
}
_BM25_KEYS = {"backend_id", "index_dir", "title_weight", "text_weight", "batch_size"}
_DENSE_KEYS = {
    "backend_id", "index_dir", "embedding_dir", "model_repo_id", "model_revision",
    "model_path", "model_content_sha256", "dimension", "dtype",
    "embedding_shard_rows", "batch_size", "nlist", "pq_m", "pq_nbits", "nprobe",
    "train_sample_size", "rerank_k", "seed", "build_threads",
}
_DATASET_KEYS = {"path", "format", "sha256"}


def load_full_corpus_config(path: str | Path) -> FullCorpusConfig:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    root = _strict_mapping(raw, _ROOT_KEYS, "config")
    if _int_value(root["schema_version"], "schema_version") != 1:
        raise ValueError("unsupported full-corpus config schema_version")
    base = config_path.parent
    corpus_raw = _strict_mapping(root["corpus"], _CORPUS_KEYS, "corpus")
    bm25_raw = _strict_mapping(root["bm25"], _BM25_KEYS, "bm25")
    dense_raw = _strict_mapping(root["dense"], _DENSE_KEYS, "dense")
    datasets_raw = _mapping(root["datasets"], "datasets")
    datasets: dict[str, DatasetInputConfig] = {}
    for name, value in datasets_raw.items():
        key = str(name)
        item = _strict_mapping(value, _DATASET_KEYS, f"dataset {key}")
        digest = _optional_sha256(item["sha256"], f"dataset {key} sha256")
        datasets[key] = DatasetInputConfig(
            name=key,
            path=_resolve(base, item["path"]),
            format=_nonempty(item["format"], f"dataset {key} format"),
            sha256=digest,
        )
    if not datasets:
        raise ValueError("datasets must be nonempty")

    top_ks = tuple(
        _int_value(value, "top_ks entry")
        for value in _sequence(root["top_ks"], "top_ks")
    )
    if not top_ks or any(value < 1 for value in top_ks) or tuple(sorted(set(top_ks))) != top_ks:
        raise ValueError("top_ks must be unique positive integers in ascending order")

    expected_source = _optional_sha256(
        corpus_raw["expected_source_sha256"], "expected_source_sha256"
    )
    model_content = _optional_sha256(
        dense_raw["model_content_sha256"], "model_content_sha256"
    )
    corpus = CorpusConfig(
        corpus_id=_nonempty(corpus_raw["corpus_id"], "corpus_id"),
        source_path=_resolve(base, corpus_raw["source_path"]),
        format=_nonempty(corpus_raw["format"], "corpus format"),
        chunk_id_prefix=_nonempty(corpus_raw["chunk_id_prefix"], "chunk_id_prefix"),
        artifact_dir=_resolve(base, corpus_raw["artifact_dir"]),
        shard_rows=_int_value(corpus_raw["shard_rows"], "corpus shard_rows"),
        expected_source_sha256=expected_source,
    )
    bm25 = Bm25Config(
        backend_id=_nonempty(bm25_raw["backend_id"], "bm25 backend_id"),
        index_dir=_resolve(base, bm25_raw["index_dir"]),
        title_weight=_float_value(bm25_raw["title_weight"], "bm25 title_weight"),
        text_weight=_float_value(bm25_raw["text_weight"], "bm25 text_weight"),
        batch_size=_int_value(bm25_raw["batch_size"], "bm25 batch_size"),
    )
    dense = DenseConfig(
        backend_id=_nonempty(dense_raw["backend_id"], "dense backend_id"),
        index_dir=_resolve(base, dense_raw["index_dir"]),
        embedding_dir=_resolve(base, dense_raw["embedding_dir"]),
        model_repo_id=_nonempty(dense_raw["model_repo_id"], "model_repo_id"),
        model_revision=(
            None
            if dense_raw["model_revision"] is None
            else _nonempty(dense_raw["model_revision"], "model_revision")
        ),
        model_path=_resolve(base, dense_raw["model_path"]),
        model_content_sha256=model_content,
        dimension=_int_value(dense_raw["dimension"], "dense dimension"),
        dtype=_nonempty(dense_raw["dtype"], "dense dtype"),
        embedding_shard_rows=_int_value(
            dense_raw["embedding_shard_rows"], "dense embedding_shard_rows"
        ),
        batch_size=_int_value(dense_raw["batch_size"], "dense batch_size"),
        nlist=_int_value(dense_raw["nlist"], "dense nlist"),
        pq_m=_int_value(dense_raw["pq_m"], "dense pq_m"),
        pq_nbits=_int_value(dense_raw["pq_nbits"], "dense pq_nbits"),
        nprobe=_int_value(dense_raw["nprobe"], "dense nprobe"),
        train_sample_size=_int_value(
            dense_raw["train_sample_size"], "dense train_sample_size"
        ),
        rerank_k=_int_value(dense_raw["rerank_k"], "dense rerank_k"),
        seed=_int_value(dense_raw["seed"], "dense seed"),
        build_threads=_int_value(dense_raw["build_threads"], "dense build_threads"),
    )
    _validate(corpus, bm25, dense, top_ks)
    return FullCorpusConfig(
        schema_version=1,
        corpus=corpus,
        bm25=bm25,
        dense=dense,
        datasets=datasets,
        top_ks=top_ks,
        output_dir=_resolve(base, root["output_dir"]),
    )


def _validate(
    corpus: CorpusConfig,
    bm25: Bm25Config,
    dense: DenseConfig,
    top_ks: tuple[int, ...],
) -> None:
    if corpus.format != "dpr_wiki18_tsv":
        raise ValueError("corpus format must be dpr_wiki18_tsv")
    if corpus.shard_rows < 1:
        raise ValueError("corpus shard_rows must be positive")
    if bm25.backend_id != BM25_BACKEND_ID:
        raise ValueError(f"bm25 backend_id must be {BM25_BACKEND_ID}")
    if bm25.title_weight <= 0 or bm25.text_weight <= 0 or bm25.batch_size < 1:
        raise ValueError("bm25 weights and batch_size must be positive")
    if dense.backend_id != DENSE_BACKEND_ID:
        raise ValueError(f"dense backend_id must be {DENSE_BACKEND_ID}")
    if dense.dimension < 1 or dense.pq_m < 1 or dense.dimension % dense.pq_m:
        raise ValueError("dense dimension must be divisible by pq_m")
    if dense.dtype != "float16":
        raise ValueError("dense dtype must be float16")
    if not 0 < dense.nprobe <= dense.nlist:
        raise ValueError("dense nprobe must be positive and no greater than nlist")
    if dense.rerank_k < max(top_ks):
        raise ValueError("dense rerank_k must cover the largest top_k")
    positive = (
        dense.embedding_shard_rows, dense.batch_size, dense.nlist, dense.pq_nbits,
        dense.train_sample_size, dense.build_threads,
    )
    if any(value < 1 for value in positive):
        raise ValueError("dense sizes and build_threads must be positive")


def _strict_mapping(value: object, keys: set[str], name: str) -> Mapping[str, object]:
    mapping = _mapping(value, name)
    actual = {str(key) for key in mapping}
    unknown = sorted(actual - keys)
    missing = sorted(keys - actual)
    if unknown:
        label = "config" if name == "config" else name
        raise ValueError(f"unknown {label} keys: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"missing {name} keys: {', '.join(missing)}")
    return {str(key): item for key, item in mapping.items()}


def _mapping(value: object, name: str) -> Mapping[object, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _sequence(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _resolve(base: Path, value: object) -> Path:
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _nonempty(value: object, name: str) -> str:
    text = str(value)
    if not text.strip():
        raise ValueError(f"{name} must be nonempty")
    return text


def _required_sha256(value: object, name: str) -> str:
    text = str(value)
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return text


def _optional_sha256(value: object, name: str) -> str | None:
    return None if value is None else _required_sha256(value, name)


def _int_value(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{name} must be an integer")
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _float_value(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{name} must be numeric")
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric") from exc
