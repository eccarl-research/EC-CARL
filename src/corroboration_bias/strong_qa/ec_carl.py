"""Shared candidate scoring and grouping for EC-CARL."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

from corroboration_bias.full_corpus.bm25 import (
    _STOPWORDS, _compile_match_query, _compile_term_fallback_query,
    BM25_QUERY_POLICY_ID, compile_full_query,
)
from corroboration_bias.retrieval import tokenize
from corroboration_bias.full_corpus.term_statistics import document_frequencies


def arm_map(function, items, *, workers, executor=None):
    if workers not in (1, 2, 3, 4, 6, 8, 12):
        raise ValueError('unsupported execution worker count')
    if executor is not None:
        return list(executor.map(function, items))
    if workers == 1:
        return list(map(function, items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items))


def _collect_shared_hits(arms):
    candidates = [hit for arm in arms.values() for hit in arm]
    sources = {(hit.corpus_manifest_sha256, hit.index_manifest_sha256) for hit in candidates}
    if len(sources) > 1:
        raise ValueError('mixed corpus/index candidates')
    return {hit.chunk_id: hit for hit in candidates}


def score_native_candidates(connection, query, ids, title_weight, text_weight,
                            *, statistics=None, execution_plan='rowid',
                            query_policy=BM25_QUERY_POLICY_ID):
    """Match compilation and empty-global-response fallback mirror native search."""
    if execution_plan not in ('rowid', 'match_stream'):
        raise ValueError('unsupported shared score execution plan')
    terms = tokenize(query)
    result = dict.fromkeys(ids, 0.)
    if not terms or not ids:
        return result, ''
    if query_policy == 'full_terms_candidate_rerank_v1':
        compiled = compile_full_query(query)
        execution_plan = 'match_stream'
    elif query_policy == BM25_QUERY_POLICY_ID:
        compiled = _compile_match_query(connection, query, terms, statistics=statistics)
    else:
        raise ValueError('unsupported shared scoring query policy')
    matched = connection.execute(
        'SELECT rowid FROM passages WHERE passages MATCH ? LIMIT 1', (compiled,)
    ).fetchone()
    if matched is None:
        fallback = _compile_term_fallback_query(connection, terms, statistics=statistics)
        if fallback:
            compiled = fallback
    placeholders = ','.join('?' for _ in ids)
    rows = connection.execute(
        'SELECT rowid, bm25(passages, ?, ?) FROM passages '
        f"WHERE passages MATCH ? AND {'+' if execution_plan == 'match_stream' else ''}rowid IN "
        f'(SELECT rowid FROM chunks WHERE chunk_id IN ({placeholders}))',
        (title_weight, text_weight, compiled, *ids),
    ).fetchall()
    mapping = dict(connection.execute(
        f'SELECT rowid, chunk_id FROM chunks WHERE chunk_id IN ({placeholders})', ids
    ).fetchall())
    if len(mapping) != len(ids):
        raise ValueError('shared candidate missing index provenance')
    for rowid, distance in rows:
        result[mapping[rowid]] = max(0., -float(distance))
    return result, compiled


def valid_control(*, auth_tokens, control_tokens, auth_idf, control_idf,
                  anchor_match, response_count):
    return (abs(auth_tokens - control_tokens) <= 2 and auth_idf > 0
            and .5 <= control_idf / auth_idf <= 2.
            and anchor_match and response_count >= 2)


def rank_shared(ids, scores, peers, *, k=10):
    if k < 1:
        raise ValueError("K must be positive")
    ranks = {}
    for arm in ("question", "authentic"):
        positive = sorted((i for i in ids if scores[arm][i] > 0),
                          key=lambda i: (-scores[arm][i], i))
        ranks[arm] = {item: rank for rank, item in enumerate(positive, 1)}
    rows = []
    for item in ids:
        base = sum(1.0 / (60 + ranks[arm][item]) for arm in ranks if item in ranks[arm])
        rows.append({"chunk_id": item, "base": base, "score": base,
                     "peer_count": len(peers[item])})
    rows.sort(key=lambda row: (-row["base"], row["chunk_id"]))
    selected = tuple(row["chunk_id"] for row in rows if row["base"] > 0)[:k]
    return selected, rows


def _relation_idf(connection, relation, count, statistics=None):
    terms = tuple(dict.fromkeys(t for t in tokenize(relation) if t not in _STOPWORDS and len(t) > 1))
    if not terms:
        return 0.
    dfs = document_frequencies(connection, terms, statistics)
    return sum(math.log((count + 1) / (dfs[t] + 1)) if t in dfs else 0 for t in terms) / len(terms)


def retained_relation(compiled, relation, anchors):
    anchor_terms = {t for a in anchors for t in tokenize(a)}
    active = set(tokenize(compiled))
    return tuple(t for t in dict.fromkeys(tokenize(relation))
                 if t not in _STOPWORDS and t not in anchor_terms and t in active)


def build_peers(ids, hits, entity_scores, anchors, *, global_pool=False):
    if global_pool:
        return {i: ids for i in ids}
    positive = sorted(v for v in entity_scores.values() if v > 0)
    cut1 = positive[len(positive) // 3] if positive else 0
    cut2 = positive[2 * len(positive) // 3] if positive else 0
    groups = {}
    keys = {}
    for i in ids:
        terms = set(tokenize(hits[i].title + ' ' + hits[i].text))
        coverage = tuple(set(tokenize(a)).issubset(terms) for a in anchors)
        value = entity_scores[i]
        bucket = 0 if value <= 0 else 1 if value <= cut1 else 2 if value <= cut2 else 3
        length = len(tokenize(hits[i].text))
        key = coverage, bucket, 0 if length <= 80 else 1 if length <= 120 else 2
        keys[i] = key
        groups.setdefault(key, []).append(i)
    return {i: tuple(groups[keys[i]]) for i in ids}
