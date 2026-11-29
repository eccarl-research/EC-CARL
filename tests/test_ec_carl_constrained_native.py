import sqlite3
from types import SimpleNamespace

import pytest

from corroboration_bias.strong_qa.ec_carl_native_constrained import NativeConstrainedAdapter, select_native
from corroboration_bias.full_corpus.bm25 import SqliteBm25Retriever, _create_schema, _insert_batch
from corroboration_bias.strong_qa.ec_carl_native_constrained import RelationSpec


@pytest.mark.parametrize("n", [0, 1, 9, 12])
def test_sparse_native_pool_is_evaluated_without_padding_or_excluding_the_question(n):
    ids = tuple(str(i) for i in range(12))
    values = {item: 12-i if i<n else 0 for i,item in enumerate(ids)}
    scores = {arm: dict(values) for arm in ("question", "authentic", "c0", "c1")}
    selected, rows, audit = select_native(ids, scores, {item: ids for item in ids}, ("c0", "c1"), k=10)
    assert len(selected) == min(n, 10)
    assert len(rows) == 12
    assert all(values[item] > 0 for item in selected)
    assert audit["actual_k"] == min(n, 10)


def test_live_retrieval_journals_new_version_and_keeps_acquisition_identical_across_ablations(tmp_path):
    database = tmp_path / "bm25.sqlite3"
    db = sqlite3.connect(database)
    _create_schema(db)
    _insert_batch(db, [(i, str(i), f"Film {i}", f"alpha directed produced authored film {i}") for i in range(1, 31)])
    db.close()
    backend = SqliteBm25Retriever.__new__(SqliteBm25Retriever)
    backend._database_path = database
    backend._title_weight = backend._text_weight = 1.
    backend._corpus_hash = "a"*64
    backend._index_hash = "b"*64
    backend._index_manifest = SimpleNamespace(backend_id="bm25_sqlite_fts5", parameters={"passage_count":30})
    events = []
    for variant in ("full_global", "no_controls", "no_ordinal", "simple_difference", "no_constraints"):
        model = NativeConstrainedAdapter(retriever=backend, candidate_depth=30, control_samples=4, selector_variant=variant)
        model.ec_qid = "q"
        model.set_question_context("Who directed alpha?")
        model.set_relation_spec(RelationSpec(("alpha",), ("directed by",)))
        ids, docs = model.retrieve(["alpha directed by"], topk=10)
        assert len(ids[0]) == len(docs[0]) == 10
        events.append(model.carl_events[-1])
    assert len({e["candidate_pool_sha256"] for e in events}) == 1
    assert all(e["queries"] == events[0]["queries"] for e in events)
    assert all(e["version"] == "ec-carl-constrained-native-20261011" and e["qid"] == "q" for e in events)
    assert {e["selector_variant"] for e in events} == set(("full_global", "no_controls", "no_ordinal", "simple_difference", "no_constraints"))


def test_retrieval_rejects_mixed_provenance_for_repeated_candidate_id():
    question = "Who directed alpha?"

    def search(request):
        return (SimpleNamespace(
            chunk_id="shared",
            corpus_manifest_sha256="corpus",
            index_manifest_sha256="first" if request.query == question else "second",
        ),)

    model = NativeConstrainedAdapter(retriever=SimpleNamespace(search=search))
    model.set_question_context(question)
    model.set_relation_spec(RelationSpec(("alpha",), ("directed by",)))

    with pytest.raises(ValueError, match="mixed corpus/index candidates"):
        model.retrieve(["alpha directed by"], topk=10)
