"""Native BM25 retrieval and preference-constrained evidence selection."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from corroboration_bias.full_corpus.bm25 import _STOPWORDS, BM25_QUERY_POLICY_ID, SqliteBm25Retriever
from corroboration_bias.full_corpus.schema import SearchRequest
from corroboration_bias.retrieval import tokenize
from .ec_carl import (
    arm_map, score_native_candidates, rank_shared,
    retained_relation, _relation_idf, valid_control, build_peers, _collect_shared_hits,
)
from .ec_carl_constrained import rank_constrained


def select_native(ids, scores, peers, controls, *, k=10, variant="full"):
    if variant not in ("full", "minus_controls", "minus_entity_calibration", "minus_constrained_fusion"):
        raise ValueError("unknown selector variant")
    base_selected, base_rows = rank_shared(ids, scores, peers, k=k)
    base = {row["chunk_id"]: row["base"] for row in base_rows}
    actual_k = len(base_selected)
    audit = {"requested_k": k, "actual_k": actual_k, "variant": variant, "swap_count": 0}
    if ids:
        chosen, _, edges, selection = rank_constrained(
            ids, base, scores, peers, controls, k=k,
            contrast="target_only" if variant == "minus_controls" else "controls",
            constrained=variant != "minus_constrained_fusion",
        )
        audit.update(selection)
        audit["edge_count"] = len(edges)
    else:
        chosen = ()
        audit.update(edge_count=0, weighted_preferences=[])
    positions = {item: index+1 for index, item in enumerate(chosen)}
    rows = [{**row, "selected": row["chunk_id"] in positions,
             "selection_rank": positions.get(row["chunk_id"]),
             "score_semantics": "base relevance; final order is selected_ids"}
            for row in base_rows]
    return tuple(chosen), rows, audit


_DEFAULT_CONTROL_RELATIONS = (
    "authored by",
    "born in",
    "directed by",
    "founded by",
    "located near",
    "married to",
    "member of",
    "produced by",
)


@dataclass(frozen=True)
class RelationSpec:
    anchor_terms: tuple[str, ...]
    relation_terms: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.anchor_terms or not self.relation_terms:
            raise ValueError("CARL relation specs require anchors and relations")
        if any(not value.strip() for value in (*self.anchor_terms, *self.relation_terms)):
            raise ValueError("CARL relation terms must be nonempty")


class NativeConstrainedAdapter:
    def __init__(
        self, *, retriever=None, index_dir=None, corpus_manifest_path=None,
        candidate_depth=10, control_samples=2, control_relations=_DEFAULT_CONTROL_RELATIONS,
        selector_variant="full_global", event_journal=None, execution_workers=1,
        execution_executor=None,
    ):
        from .ec_carl_confirmatory import VARIANTS

        if selector_variant not in VARIANTS:
            raise ValueError("unknown selector variant")
        if candidate_depth < 1 or control_samples < 1:
            raise ValueError("candidate depth and control count must be positive")
        if execution_workers not in (1, 2, 3, 4, 6, 8, 12):
            raise ValueError("unsupported execution worker count")
        if retriever is None:
            if index_dir is None or corpus_manifest_path is None:
                raise ValueError("index_dir and corpus_manifest_path are required")
            retriever = SqliteBm25Retriever(index_dir, corpus_manifest_path)
        self._retriever = retriever
        self.candidate_depth = candidate_depth
        self.control_samples = control_samples
        self.control_relations = tuple(control_relations)
        self.selector_variant = selector_variant
        self.event_journal = Path(event_journal) if event_journal else None
        self.execution_workers = execution_workers
        self.execution_executor = execution_executor
        self._active_spec = None
        self._question_context = None
        self._last_selection_audit = {}
        self.logical_batch_count = 0
        self.physical_query_count = 0
        self.shared_score_query_count = 0
        self.carl_applied_count = 0
        self.carl_skipped_count = 0
        self.carl_events = []

    def set_relation_spec(self, spec):
        self._active_spec = spec

    def set_question_context(self, question):
        self._question_context = " ".join(question.split()) if question else None

    def retrieve(self, queries, topk=1, max_query_length=None):
        del max_query_length
        self.logical_batch_count += 1
        id_rows = []
        doc_rows = []
        for raw_query in queries:
            query = str(raw_query)
            spec = self._active_spec
            if spec is not None and self._question_context:
                hits = self._controlled_search(query, spec, topk, question=self._question_context)
            else:
                self.physical_query_count += 1
                hits = tuple(self._retriever.search(SearchRequest(query=query, top_k=topk)))
                if spec is not None:
                    self.carl_skipped_count += 1
                    self.carl_events.append({
                        "query": query, "applied": False,
                        "skip_reason": "missing_question_context",
                        "selected_chunk_ids": [hit.chunk_id for hit in hits],
                    })
            id_rows.append([hit.chunk_id for hit in hits])
            doc_rows.append([hit.text for hit in hits])
        return np.asarray(id_rows, dtype=object), np.asarray(doc_rows, dtype=object)

    def _controlled_search(self, query, spec, topk, *, question):
        anchors = ' '.join(spec.anchor_terms).casefold()
        relation = ' '.join(spec.relation_terms).casefold()
        authentic = ' '.join((anchors, relation))
        available = [r for r in self.control_relations
                     if set(tokenize(r)) - _STOPWORDS != set(tokenize(relation)) - _STOPWORDS]
        available.sort(key=lambda r: hashlib.sha256(f'{authentic}|{r}'.encode()).hexdigest())
        relations = available[:self.control_samples]
        queries = {'question': question, 'authentic': authentic, 'entity': anchors}
        queries.update({f'control{n}': f'{anchors} {r}' for n, r in enumerate(relations)})
        items = list(queries.items())
        self.physical_query_count += len(items)
        def acquire(item):
            arm, q = item
            return arm, tuple(self._retriever.search(SearchRequest(query=q, top_k=max(topk, self.candidate_depth))))
        arms = dict(arm_map(acquire, items, workers=self.execution_workers, executor=self.execution_executor))
        hits = _collect_shared_hits(arms)
        ids = tuple(sorted(hits))
        backend = self._retriever
        uri = f'file:{backend._database_path.as_posix()}?mode=ro'
        def score_arm(item):
            arm, q = item
            db = sqlite3.connect(uri, uri=True)
            try:
                values, compilation = score_native_candidates(
                    db, q, ids, backend._title_weight, backend._text_weight,
                    statistics=getattr(backend, '_query_statistics', None),
                    execution_plan=getattr(backend, '_shared_score_plan', 'rowid'),
                    query_policy=getattr(backend, '_query_policy', BM25_QUERY_POLICY_ID))
            finally:
                db.close()
            return arm, values, compilation
        scored = arm_map(score_arm, items, workers=self.execution_workers, executor=self.execution_executor)
        scores = {a: values for a, values, _ in scored}
        compiled = {a: compilation for a, _, compilation in scored}
        self.shared_score_query_count += len(items)
        connection = sqlite3.connect(uri, uri=True)
        try:
            connection.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.ecac_query_vocab USING fts5vocab(main, passages, 'row')")
            count = int(backend._index_manifest.parameters['passage_count'])
            auth_retained = retained_relation(compiled['authentic'], relation, spec.anchor_terms)
            statistics = getattr(backend, '_query_statistics', None)
            auth_idf = _relation_idf(connection, ' '.join(auth_retained), count, statistics)
            controls = []
            validity = []
            anchor_tokens = set(tokenize(anchors))
            for n, r in enumerate(relations):
                arm = f'control{n}'
                positive = [i for i in ids if scores[arm][i] > 0]
                anchor_match = any(anchor_tokens.issubset(set(tokenize(hits[i].title + ' ' + hits[i].text))) for i in positive)
                ctrl_retained = retained_relation(compiled[arm], r, spec.anchor_terms)
                ctrl_idf = _relation_idf(connection, ' '.join(ctrl_retained), count, statistics)
                valid = valid_control(auth_tokens=len(tokenize(compiled['authentic'])),
                                      control_tokens=len(tokenize(compiled[arm])),
                                      auth_idf=auth_idf, control_idf=ctrl_idf,
                                      anchor_match=anchor_match, response_count=len(positive))
                valid = (valid and bool(auth_retained) and bool(ctrl_retained)
                         and compiled[arm] != compiled['authentic']
                         and compiled[arm] != compiled['entity'])
                validity.append({'arm': arm, 'valid': valid, 'relation_idf': ctrl_idf,
                                 'response_count': len(positive), 'anchor_match': anchor_match,
                                 'retained_relation': ctrl_retained,
                                 'effective_tokens': len(tokenize(compiled[arm]))})
                if valid:
                    controls.append(arm)
        finally:
            connection.close()
        from .ec_carl_confirmatory import select_confirmatory

        peers = build_peers(ids, hits, scores['entity'], spec.anchor_terms)
        selected, rows, self._last_selection_audit = select_confirmatory(
            ids, scores, peers, tuple(controls), k=topk, variant=self.selector_variant)
        self.carl_applied_count += 1
        event = {'version': 'ec-carl-constrained-native-20261011',
                 'selector_variant': self.selector_variant, 'selector_audit': self._last_selection_audit, 'applied': True, 'mode': 'full',
                 'query_policy': getattr(backend, '_query_policy', BM25_QUERY_POLICY_ID),
                 'cardinality_policy': 'k_cap_real_matches_20261006',
                 'requested_k': topk, 'actual_k': len(selected),
                 'evidence_shortfall': max(0, topk - len(selected)),
                 'real_base_match_count': sum(row['base'] > 0 for row in rows),
                 'execution_workers': self.execution_workers,
                 'qid': getattr(self, 'ec_qid', None),
                 'auth_retained_relation': auth_retained,
                 'acquisition_query_count': len(queries), 'shared_score_query_count': len(queries),
                 'query': query, 'queries': queries, 'compiled_queries': compiled,
                 'candidate_ids': ids, 'candidate_pool_sha256': hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                 'scores': scores, 'validity': validity, 'valid_controls': controls,
                 'peers': peers, 'ranking': rows, 'selected_ids': selected,
                 'arm_top_ids': {a: [h.chunk_id for h in v] for a, v in arms.items()},
                 'corpus_hash': backend.corpus_manifest_sha256,
                 'index_hash': backend.index_manifest_sha256}
        self.carl_events.append(event)
        if self.event_journal:
            self.event_journal.parent.mkdir(parents=True, exist_ok=True)
            with self.event_journal.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
        return tuple(hits[i] for i in selected)

