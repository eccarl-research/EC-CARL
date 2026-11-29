from __future__ import annotations

import csv
import gzip
import io
import json
import shutil
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, cast

from .config import Bm25CorpusConfig, FullCorpusConfig
from .artifacts import prepare_staging_directory, publish_staging_directory
from .titles import normalize_wikipedia_title
from .hashing import canonical_json_bytes, sha256_path
from .schema import CorpusChunk, CorpusManifest


def iter_dpr_wiki18(path: str | Path, prefix: str) -> Iterator[CorpusChunk]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"corpus source not found: {source}")
    if not prefix.strip() or ":" in prefix:
        raise ValueError("chunk id prefix must be nonempty and cannot contain ':'")

    previous_numeric_id: int | None = None
    try:
        handle = source.open("r", encoding="utf-8-sig", newline="")
        with handle:
            reader = csv.reader(handle, delimiter="\t", quotechar='"')
            try:
                header = next(reader)
            except StopIteration as exc:
                raise ValueError("DPR corpus is empty") from exc
            if header != ["id", "text", "title"]:
                raise ValueError(
                    f"unexpected DPR header: expected ['id', 'text', 'title'], got {header!r}"
                )
            for row_number, row in enumerate(reader, 2):
                if len(row) != 3:
                    raise ValueError(
                        f"DPR row {row_number} must contain exactly three columns"
                    )
                source_id, text, title = row
                if "\x00" in source_id or "\x00" in text or "\x00" in title:
                    raise ValueError(f"DPR row {row_number} contains a NUL byte")
                source_id = source_id.strip()
                title = title.strip()
                text = text.replace("\r\n", "\n").replace("\r", "\n")
                if not source_id:
                    raise ValueError(f"source_id must be nonempty at row {row_number}")
                if not text.strip():
                    raise ValueError(f"text must be nonempty at row {row_number}")
                if not title:
                    raise ValueError(f"title must be nonempty at row {row_number}")
                try:
                    numeric_id = int(source_id)
                except ValueError as exc:
                    raise ValueError(
                        f"source id must be an integer at row {row_number}: {source_id!r}"
                    ) from exc
                if previous_numeric_id is not None and numeric_id <= previous_numeric_id:
                    raise ValueError(
                        "duplicate or non-increasing source id "
                        f"at row {row_number}: {source_id}"
                    )
                previous_numeric_id = numeric_id
                yield CorpusChunk(
                    chunk_id=f"{prefix}:{source_id}",
                    source_id=source_id,
                    title=title,
                    text=text,
                )
    except UnicodeDecodeError as exc:
        raise ValueError(f"corpus source is not valid UTF-8: {source}") from exc


def prepare_corpus(
    config: Bm25CorpusConfig | FullCorpusConfig, *, force: bool = False
) -> CorpusManifest:
    corpus = config.corpus
    if corpus.format != "dpr_wiki18_tsv":
        raise ValueError(f"unsupported corpus format: {corpus.format}")
    source_sha256 = sha256_path(corpus.source_path)
    if (
        corpus.expected_source_sha256 is not None
        and source_sha256 != corpus.expected_source_sha256
    ):
        raise ValueError(
            "corpus source checksum mismatch: expected "
            f"{corpus.expected_source_sha256}, got {source_sha256}"
        )

    target = corpus.artifact_dir.resolve()
    staging = corpus.staging_dir.resolve()
    _validate_artifact_target(target)
    _validate_artifact_target(staging)
    staging = prepare_staging_directory(
        target, force=force, label="corpus artifact"
    )

    shard_entries: list[dict[str, object]] = []
    title_connection: sqlite3.Connection | None = None
    passage_count = 0
    shard_index = 0
    writer: io.TextIOWrapper | None = None
    shard_path: Path | None = None
    shard_count = 0
    try:
        title_inventory_path = staging / "title_inventory.sqlite3"
        title_connection = sqlite3.connect(title_inventory_path)
        title_connection.execute(
            "CREATE TABLE titles (normalized_title TEXT PRIMARY KEY, title TEXT NOT NULL) WITHOUT ROWID"
        )
        title_batch: list[tuple[str, str]] = []
        for chunk in iter_dpr_wiki18(corpus.source_path, corpus.chunk_id_prefix):
            if writer is None:
                shard_path = staging / "shards" / f"part-{shard_index:05d}.jsonl.gz"
                writer = _open_deterministic_gzip_text(shard_path)
                shard_count = 0
            writer.write(
                canonical_json_bytes(chunk.to_record()).decode("utf-8") + "\n"
            )
            passage_count += 1
            shard_count += 1
            title_batch.append((normalize_wikipedia_title(chunk.title), chunk.title))
            if shard_count == corpus.shard_rows:
                title_connection.executemany(
                    "INSERT OR IGNORE INTO titles(normalized_title, title) VALUES (?, ?)",
                    title_batch,
                )
                title_connection.commit()
                title_batch.clear()
                writer.close()
                assert shard_path is not None
                shard_entries.append(_shard_entry(staging, shard_path, shard_count))
                writer = None
                shard_path = None
                shard_index += 1
        if writer is not None:
            writer.close()
            assert shard_path is not None
            shard_entries.append(_shard_entry(staging, shard_path, shard_count))
            writer = None
        if title_batch:
            title_connection.executemany(
                "INSERT OR IGNORE INTO titles(normalized_title, title) VALUES (?, ?)",
                title_batch,
            )
            title_connection.commit()
            title_batch.clear()
        if passage_count == 0:
            raise ValueError("corpus source contains no passages")
        title_count = int(
            title_connection.execute("SELECT count(*) FROM titles").fetchone()[0]
        )
        integrity = str(
            title_connection.execute("PRAGMA integrity_check").fetchone()[0]
        )
        if integrity != "ok":
            raise ValueError(f"title inventory integrity check failed: {integrity}")
        title_connection.close()
        title_connection = None

        manifest = CorpusManifest(
            schema_version=1,
            corpus_id=corpus.corpus_id,
            source_filename=corpus.source_path.name,
            source_sha256=source_sha256,
            source_format=corpus.format,
            chunk_id_prefix=corpus.chunk_id_prefix,
            passage_count=passage_count,
            title_count=title_count,
            shard_rows=corpus.shard_rows,
            shards=tuple(shard_entries),
            created_at_utc=_utc_now(),
            title_inventory_path="title_inventory.sqlite3",
            title_inventory_sha256=sha256_path(title_inventory_path),
        )
        manifest_path = staging / "corpus_manifest.json"
        manifest_path.write_bytes(canonical_json_bytes(manifest.to_record()) + b"\n")
        loaded, _ = load_corpus_manifest(manifest_path)
        if loaded != manifest:
            raise AssertionError("corpus manifest did not round-trip")
        publish_staging_directory(staging, target)
        return manifest
    except BaseException:
        if writer is not None:
            writer.close()
        if title_connection is not None:
            title_connection.close()
        if staging.exists():
            shutil.rmtree(staging)
        raise


def load_corpus_manifest(path: str | Path) -> tuple[CorpusManifest, str]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"corpus manifest not found: {manifest_path}")
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed corpus manifest: {manifest_path}") from exc
    if not isinstance(value, dict):
        raise ValueError("corpus manifest root must be an object")
    return CorpusManifest.from_record(value), sha256_path(manifest_path)


def iter_corpus_shards(manifest_path: str | Path) -> Iterator[CorpusChunk]:
    manifest, _ = load_corpus_manifest(manifest_path)
    root = Path(manifest_path).resolve().parent
    observed = 0
    for shard in manifest.shards:
        path_value = shard.get("path")
        rows_value = shard.get("rows")
        digest_value = shard.get("sha256")
        if not isinstance(path_value, str) or not isinstance(rows_value, int):
            raise ValueError("invalid corpus shard metadata")
        shard_path = (root / path_value).resolve()
        if root not in shard_path.parents:
            raise ValueError(f"corpus shard escapes artifact directory: {path_value}")
        if sha256_path(shard_path) != digest_value:
            raise ValueError(f"corpus shard checksum mismatch: {path_value}")
        shard_rows = 0
        with gzip.open(shard_path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"malformed corpus shard JSON at {path_value}:{line_number}"
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError(
                        f"non-object corpus shard row at {path_value}:{line_number}"
                    )
                yield CorpusChunk.from_record(record)
                shard_rows += 1
                observed += 1
        if shard_rows != rows_value:
            raise ValueError(
                f"corpus shard row-count mismatch for {path_value}: "
                f"expected {rows_value}, got {shard_rows}"
            )
    if observed != manifest.passage_count:
        raise ValueError(
            "corpus passage-count mismatch: "
            f"expected {manifest.passage_count}, got {observed}"
        )


def lookup_corpus_titles(
    manifest_path: str | Path, titles: list[str] | tuple[str, ...]
) -> tuple[bool, ...]:
    manifest, _ = load_corpus_manifest(manifest_path)
    if manifest.title_inventory_path is None or manifest.title_inventory_sha256 is None:
        raise ValueError("corpus manifest has no title inventory")
    root = Path(manifest_path).resolve().parent
    inventory_path = (root / manifest.title_inventory_path).resolve()
    if root not in inventory_path.parents:
        raise ValueError("title inventory escapes corpus artifact directory")
    if sha256_path(inventory_path) != manifest.title_inventory_sha256:
        raise ValueError("title inventory checksum mismatch")
    normalized = [normalize_wikipedia_title(title) for title in titles]
    if not normalized:
        return ()
    placeholders = ",".join("?" for _ in normalized)
    uri = f"file:{inventory_path.as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        present = {
            str(row[0])
            for row in connection.execute(
                f"SELECT normalized_title FROM titles WHERE normalized_title IN ({placeholders})",
                normalized,
            )
        }
    finally:
        connection.close()
    return tuple(value in present for value in normalized)


def _open_deterministic_gzip_text(path: Path) -> io.TextIOWrapper:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.open("wb")
    compressed = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
    return io.TextIOWrapper(
        cast(BinaryIO, compressed), encoding="utf-8", newline="\n"
    )


def _shard_entry(root: Path, path: Path, rows: int) -> dict[str, object]:
    return {
        "path": path.relative_to(root).as_posix(),
        "rows": rows,
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
    }


def _validate_artifact_target(path: Path) -> None:
    lowered = [part.casefold() for part in path.parts]
    valid = any(
        lowered[index : index + 2] == ["artifacts", "full_corpus"]
        for index in range(max(0, len(lowered) - 1))
    )
    if not valid:
        raise ValueError(
            "full-corpus artifact directory must be below artifacts/full_corpus: "
            f"{path}"
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
