from __future__ import annotations

import json
import re
import shutil
import sqlite3
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from corroboration_bias.retrieval import tokenize

from . import BM25_BACKEND_ID
from .artifacts import prepare_staging_directory, publish_staging_directory
from .base import validate_hits
from .config import Bm25CorpusConfig, FullCorpusConfig
from .corpus import iter_corpus_shards, load_corpus_manifest
from .hashing import canonical_json_bytes, sha256_path
from .schema import IndexManifest, RetrievalHit, SearchRequest
from .term_statistics import VocabularyStatisticsCache, document_frequencies as _native_document_frequencies


BM25_QUERY_POLICY_ID = "fts5-entity-rare-or-v1"

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")
_QUESTION_OPENERS = {
    "are",
    "can",
    "did",
    "do",
    "does",
    "how",
    "is",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
}
_NAME_CONNECTORS = {"and", "for", "in", "of", "the"}
_STOPWORDS = _QUESTION_OPENERS | {
    "a",
    "an",
    "as",
    "at",
    "be",
    "been",
    "being",
    "both",
    "by",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "hers",
    "him",
    "his",
    "i",
    "it",
    "its",
    "me",
    "my",
    "on",
    "or",
    "our",
    "same",
    "she",
    "that",
    "their",
    "them",
    "they",
    "this",
    "to",
    "we",
    "with",
    "you",
    "your",
}


class SqliteBm25Retriever:
    def __init__(
        self,
        index_dir: str | Path,
        corpus_manifest_path: str | Path,
        *,
        verify_artifacts: bool = True,
        execution_optimized: bool = False,
        query_policy: str = BM25_QUERY_POLICY_ID,
    ) -> None:
        if query_policy not in (BM25_QUERY_POLICY_ID, 'full_terms_candidate_rerank_v1'):
            raise ValueError('unsupported BM25 query policy')
        self._query_policy = query_policy
        self._index_dir = Path(index_dir).resolve()
        self._corpus_manifest, self._corpus_hash = load_corpus_manifest(
            corpus_manifest_path
        )
        manifest_path = self._index_dir / "index_manifest.json"
        self._index_manifest, self._index_hash = load_index_manifest(manifest_path)
        if self._index_manifest.backend_id != BM25_BACKEND_ID:
            raise ValueError(
                f"unexpected BM25 backend: {self._index_manifest.backend_id}"
            )
        if self._index_manifest.corpus_manifest_sha256 != self._corpus_hash:
            raise ValueError(
                "corpus manifest hash mismatch: index was built from "
                f"{self._index_manifest.corpus_manifest_sha256}, got {self._corpus_hash}"
            )
        self._database_path = self._index_dir / "bm25.sqlite3"
        if verify_artifacts:
            _verify_artifact_files(self._index_dir, self._index_manifest)
        parameters = self._index_manifest.parameters
        self._title_weight = _as_float(parameters["title_weight"], "title_weight")
        self._text_weight = _as_float(parameters["text_weight"], "text_weight")
        self._query_statistics = (VocabularyStatisticsCache(
            source_identity=(self._corpus_hash, self._index_hash)
        ) if execution_optimized else None)
        self._shared_score_plan = 'match_stream' if execution_optimized else 'rowid'

    @property
    def retriever_id(self) -> str:
        return self._index_manifest.backend_id

    @property
    def corpus_manifest_sha256(self) -> str:
        return self._corpus_hash

    @property
    def index_manifest_sha256(self) -> str:
        return self._index_hash

    def search(self, request: SearchRequest) -> tuple[RetrievalHit, ...]:
        if request.filters:
            raise ValueError("sqlite BM25 does not support filters")
        terms = tokenize(request.query)
        if not terms:
            raise ValueError("query contains no searchable tokens")
        uri = f"file:{self._database_path.as_posix()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            statistics = getattr(self, '_query_statistics', None)
            policy = getattr(self, '_query_policy', BM25_QUERY_POLICY_ID)
            match_query = (compile_bounded_seed(connection, request.query, statistics=statistics)
                           if policy == 'full_terms_candidate_rerank_v1' else
                           _compile_match_query(connection, request.query, terms, statistics=statistics))
            raw_limit = max(request.top_k * 16, request.top_k)
            raw_rows = _execute_bm25_query(
                connection,
                match_query=match_query,
                raw_limit=raw_limit,
                title_weight=self._title_weight,
                text_weight=self._text_weight,
            )
            if not raw_rows:
                fallback_query = _compile_term_fallback_query(connection, terms, statistics=statistics)
                if fallback_query and fallback_query != match_query:
                    raw_rows = _execute_bm25_query(
                        connection,
                        match_query=fallback_query,
                        raw_limit=raw_limit,
                        title_weight=self._title_weight,
                        text_weight=self._text_weight,
                    )
            rows: list[tuple[int, str, str, float]] = [
                (int(row[0]), str(row[1]), str(row[2]), float(row[3]))
                for row in raw_rows
            ]
            if policy == 'full_terms_candidate_rerank_v1':
                rows = rerank_candidate_rows(connection, rows, request.query,
                                             self._title_weight, self._text_weight)
            row_ids = [int(row[0]) for row in rows]
            chunk_ids = _chunk_ids(connection, row_ids)
        finally:
            connection.close()

        deduplicated: list[tuple[int, str, str, float]] = []
        seen_titles: set[str] = set()
        for row in rows:
            normalized_title = str(row[1]).strip().casefold()
            if normalized_title in seen_titles:
                continue
            seen_titles.add(normalized_title)
            deduplicated.append(row)
            if len(deduplicated) >= request.top_k:
                break
        deduplicated.sort(
            key=lambda row: (float(row[3]), chunk_ids[int(row[0])])
        )
        hits = tuple(
            RetrievalHit(
                chunk_id=chunk_ids[int(row[0])],
                title=str(row[1]),
                text=str(row[2]),
                score=-float(row[3]),
                rank=rank,
                retriever_id=self.retriever_id,
                corpus_manifest_sha256=self.corpus_manifest_sha256,
                index_manifest_sha256=self.index_manifest_sha256,
            )
            for rank, row in enumerate(deduplicated, 1)
        )
        return validate_hits(request, hits)


def compile_full_query(query: str) -> str:
    terms = list(dict.fromkeys(tokenize(query)))
    content = [t for t in terms if t not in _STOPWORDS and len(t) > 1]
    selected = content or terms
    if not selected:
        raise ValueError('query contains no searchable tokens')
    return ' OR '.join(f'"{_fts_quote(t)}"' for t in selected)


def compile_bounded_seed(connection, query, *, statistics=None):
    phrases = _capitalized_phrases(query)
    groups = phrases if phrases else [query]
    all_terms = list(dict.fromkeys(t for g in groups for t in tokenize(g)
                                  if t not in _STOPWORDS and len(t) > 1))
    frequencies = _native_document_frequencies(connection, all_terms, statistics)
    clauses = []
    for group in groups:
        terms = list(dict.fromkeys(t for t in tokenize(group) if t in frequencies))
        terms.sort(key=lambda t: (frequencies[t], t))
        chosen = terms[:2]
        if chosen:
            clauses.append(' AND '.join(f'"{_fts_quote(t)}"' for t in chosen))
    if not clauses:
        return compile_full_query(query)
    return ' OR '.join(f'({c})' for c in dict.fromkeys(clauses))


def rerank_candidate_rows(connection, rows, query, title_weight, text_weight):
    if not rows:
        return []
    rowids = [int(r[0]) for r in rows]
    placeholders = ','.join('?' for _ in rowids)
    scores = dict(connection.execute(
        'SELECT rowid, bm25(passages, ?, ?) FROM passages '
        f'WHERE passages MATCH ? AND +rowid IN ({placeholders})',
        (title_weight, text_weight, compile_full_query(query), *rowids),
    ).fetchall())
    reranked = [(r[0], r[1], r[2], float(scores.get(r[0], 0.))) for r in rows]
    return sorted(reranked, key=lambda r: (r[3], r[0]))


def _execute_bm25_query(
    connection: sqlite3.Connection,
    *,
    match_query: str,
    raw_limit: int,
    title_weight: float,
    text_weight: float,
) -> list[tuple[object, ...]]:
    return connection.execute(
        """
        SELECT rowid, title, text, bm25(passages, ?, ?) AS distance
        FROM passages
        WHERE passages MATCH ?
        ORDER BY distance ASC, rowid ASC
        LIMIT ?
        """,
        (title_weight, text_weight, match_query, raw_limit),
    ).fetchall()


def _compile_term_fallback_query(
    connection: sqlite3.Connection, terms: list[str], *, statistics=None
) -> str:
    connection.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.ecac_query_vocab "
        "USING fts5vocab(main, passages, 'row')"
    )
    unique_terms = list(dict.fromkeys(terms))
    content_terms = [
        term for term in unique_terms if term not in _STOPWORDS and len(term) > 1
    ]
    if not content_terms:
        content_terms = unique_terms[:1]
    frequencies = _native_document_frequencies(connection, content_terms, statistics)
    ranked = sorted(
        (
            frequencies[term],
            position,
            term,
        )
        for position, term in enumerate(content_terms)
        if term in frequencies
    )
    selected = [term for _, _, term in ranked[:4]]
    return " OR ".join(f'"{_fts_quote(term)}"' for term in selected)


def _compile_match_query(
    connection: sqlite3.Connection, query: str, terms: list[str], *, statistics=None
) -> str:
    entity_clauses = _select_query_clauses(query, document_frequencies={})
    if len(entity_clauses) >= 2:
        return " OR ".join(
            f'"{_fts_quote(clause)}"' for clause in entity_clauses
        )
    connection.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.ecac_query_vocab "
        "USING fts5vocab(main, passages, 'row')"
    )
    unique_terms = list(dict.fromkeys(terms))
    content_terms = [
        term for term in unique_terms if term not in _STOPWORDS and len(term) > 1
    ]
    document_frequencies: dict[str, int] = {}
    if content_terms:
        document_frequencies = _native_document_frequencies(connection, content_terms, statistics)
    clauses = _select_query_clauses(
        query,
        document_frequencies=document_frequencies,
    )
    if not clauses:
        clauses = unique_terms[:1]
    return " OR ".join(f'"{_fts_quote(clause)}"' for clause in clauses)


def _select_query_clauses(
    query: str,
    *,
    document_frequencies: Mapping[str, int],
) -> list[str]:
    phrases = _capitalized_phrases(query)[:4]
    if len(phrases) >= 2:
        return phrases
    phrase_terms = {term for phrase in phrases for term in tokenize(phrase)}
    candidates = [
        (frequency, position, term)
        for position, term in enumerate(dict.fromkeys(tokenize(query)))
        if term not in _STOPWORDS
        and len(term) > 1
        and term not in phrase_terms
        and (frequency := document_frequencies.get(term)) is not None
    ]
    candidates.sort()
    rare_budget = 2 - len(phrases)
    rare_terms = [term for _, _, term in candidates[:rare_budget]]
    return [*phrases, *rare_terms]


def _capitalized_phrases(query: str) -> list[str]:
    words = _WORD_RE.findall(query)
    phrases: list[str] = []
    current: list[str] = []

    def emit() -> None:
        while current and current[-1].casefold() in _NAME_CONNECTORS:
            current.pop()
        if sum(word.casefold() not in _NAME_CONNECTORS for word in current) >= 2:
            phrase = " ".join(current)
            phrases.append(phrase)
            lowered = [word.casefold() for word in current]
            if "and" in lowered:
                split = lowered.index("and")
                left = current[:split]
                right = current[split + 1 :]
                if len(left) >= 2:
                    phrases.append(" ".join(left))
                if len(right) >= 2:
                    phrases.append(" ".join(right))
        current.clear()

    for position, word in enumerate(words):
        lowered = word.casefold()
        if position == 0 and lowered in _QUESTION_OPENERS:
            continue
        if word[0].isupper() or (current and lowered in _NAME_CONNECTORS):
            current.append(word)
        else:
            emit()
    emit()
    return list(dict.fromkeys(phrases))


def _fts_quote(value: str) -> str:
    return value.replace('"', '""')


def _chunk_ids(
    connection: sqlite3.Connection, row_ids: list[int]
) -> dict[int, str]:
    if not row_ids:
        return {}
    placeholders = ",".join("?" for _ in row_ids)
    rows = connection.execute(
        f"SELECT rowid, chunk_id FROM chunks WHERE rowid IN ({placeholders})",
        row_ids,
    ).fetchall()
    result = {int(row[0]): str(row[1]) for row in rows}
    if len(result) != len(set(row_ids)):
        raise ValueError("BM25 result row is missing chunk provenance")
    return result


def build_bm25_index(
    config: Bm25CorpusConfig | FullCorpusConfig, *, force: bool = False
) -> IndexManifest:
    corpus_manifest, corpus_hash = load_corpus_manifest(config.corpus.manifest_path)
    target = config.bm25.index_dir.resolve()
    staging = target.with_name(f".{target.name}.staging")
    _validate_artifact_target(target)
    _validate_artifact_target(staging)
    staging = prepare_staging_directory(target, force=force, label="BM25 index")
    database_path = staging / "bm25.sqlite3"
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(database_path)
        _create_schema(connection)
        batch: list[tuple[int, str, str, str]] = []
        rowid = 0
        for chunk in iter_corpus_shards(config.corpus.manifest_path):
            rowid += 1
            batch.append((rowid, chunk.chunk_id, chunk.title, chunk.text))
            if len(batch) >= config.bm25.batch_size:
                _insert_batch(connection, batch)
                batch.clear()
        if batch:
            _insert_batch(connection, batch)
        observed = int(connection.execute("SELECT count(*) FROM chunks").fetchone()[0])
        if observed != corpus_manifest.passage_count:
            raise ValueError(
                f"BM25 row-count mismatch: expected {corpus_manifest.passage_count}, got {observed}"
            )
        connection.execute("INSERT INTO passages(passages) VALUES('optimize')")
        connection.execute("ANALYZE")
        connection.commit()
        check = str(connection.execute("PRAGMA integrity_check").fetchone()[0])
        if check != "ok":
            raise ValueError(f"SQLite integrity check failed: {check}")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.close()
        connection = None

        manifest = IndexManifest(
            schema_version=1,
            backend_id=config.bm25.backend_id,
            backend_version=sqlite3.sqlite_version,
            corpus_manifest_sha256=corpus_hash,
            parameters={
                "tokenizer": "unicode61",
                "title_weight": config.bm25.title_weight,
                "text_weight": config.bm25.text_weight,
                "batch_size": config.bm25.batch_size,
                "passage_count": observed,
            },
            artifact_files=(
                {
                    "path": "bm25.sqlite3",
                    "bytes": database_path.stat().st_size,
                    "sha256": sha256_path(database_path),
                },
            ),
            created_at_utc=_utc_now(),
        )
        (staging / "index_manifest.json").write_bytes(
            canonical_json_bytes(manifest.to_record()) + b"\n"
        )
        publish_staging_directory(staging, target)
        return manifest
    except BaseException:
        if connection is not None:
            connection.close()
        if staging.exists():
            shutil.rmtree(staging)
        raise


def load_index_manifest(path: str | Path) -> tuple[IndexManifest, str]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"index manifest not found: {manifest_path}")
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed index manifest: {manifest_path}") from exc
    if not isinstance(value, dict):
        raise ValueError("index manifest root must be an object")
    return IndexManifest.from_record(value), sha256_path(manifest_path)


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    try:
        connection.execute(
            "CREATE TABLE chunks ("
            "rowid INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE, "
            "title TEXT NOT NULL, text TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE VIRTUAL TABLE passages USING fts5("
            "title, text, content='chunks', content_rowid='rowid', tokenize='unicode61')"
        )
    except sqlite3.OperationalError as exc:
        if "fts5" in str(exc).casefold():
            raise RuntimeError("this Python SQLite build does not provide FTS5") from exc
        raise


def _insert_batch(
    connection: sqlite3.Connection, batch: list[tuple[int, str, str, str]]
) -> None:
    with connection:
        connection.executemany(
            "INSERT INTO chunks(rowid, chunk_id, title, text) VALUES (?, ?, ?, ?)",
            batch,
        )
        connection.executemany(
            "INSERT INTO passages(rowid, title, text) VALUES (?, ?, ?)",
            ((rowid, title, text) for rowid, _, title, text in batch),
        )


def _verify_artifact_files(root: Path, manifest: IndexManifest) -> None:
    for entry in manifest.artifact_files:
        relative = entry.get("path")
        expected = entry.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise ValueError("invalid index artifact metadata")
        path = (root / relative).resolve()
        if root not in path.parents:
            raise ValueError(f"index artifact escapes index directory: {relative}")
        actual = sha256_path(path)
        if actual != expected:
            raise ValueError(
                f"index artifact checksum mismatch for {relative}: expected {expected}, got {actual}"
            )


def _validate_artifact_target(path: Path) -> None:
    lowered = [part.casefold() for part in path.parts]
    if not any(
        lowered[index : index + 2] == ["artifacts", "full_corpus"]
        for index in range(max(0, len(lowered) - 1))
    ):
        raise ValueError(
            "BM25 index directory must be below artifacts/full_corpus: " f"{path}"
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _as_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{name} must be numeric")
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric") from exc
