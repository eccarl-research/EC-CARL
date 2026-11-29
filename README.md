# EC-CARL

**EC-CARL: Contrastive Evidence Calibration for Retrieval-Augmented Generation**

EC-CARL takes a question and the head entity and target relation for one
reasoning step. It constructs a shared BM25 candidate pool, compares passages
under entity-preserving relation controls, and selects evidence using weighted
within-group preferences.

## Installation

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

Use Python 3.11 or later. The BM25 index uses SQLite FTS5.

## Run a retrieval step

Pass an existing SQLite BM25 index and its corpus manifest, then supply the
question and the entity and relation for the current step.

```python
from corroboration_bias.strong_qa.ec_carl_native_constrained import (
    NativeConstrainedAdapter,
    RelationSpec,
)

question = "Which musical did Jacques Demy direct?"
selector = NativeConstrainedAdapter(
    index_dir="artifacts/full_corpus/bm25",
    corpus_manifest_path="artifacts/full_corpus/corpus/corpus_manifest.json",
)
selector.set_question_context(question)
selector.set_relation_spec(RelationSpec(("Jacques Demy",), ("directed by",)))
passage_ids, passages = selector.retrieve(["Jacques Demy directed by"], topk=10)
```

Extract the DPR Wikipedia archive, then build a corpus and index from the TSV
with columns
`id`, `text`, and `title`:

```bash
python examples/build_index.py /path/to/psgs_w100.tsv artifacts/full_corpus
```

## Run evidence selection and ablations

Use `select_confirmatory(ids, scores, peers, controls, k=10, variant=...)` from
`strong_qa/ec_carl_confirmatory.py` to run directly on a shared pool. Supply
per-query retrieval scores under `question`, `authentic`, and each named control,
plus a partition of the candidate IDs under `peers`.

| Paper configuration | `variant` or `selector_variant` |
| --- | --- |
| EC-CARL | `full_global` |
| Target-rank preference | `no_controls` |
| Raw-score contrast | `no_ordinal` |
| Score-difference fusion | `simple_difference` |
| Topological truncation | `no_constraints` |

The selector returns selected passage IDs, ranking details, and an audit of
the selection. The full selector uses strict agreement across valid controls,
mean advantage-gap weights, and group-preserving swaps. The passage budget
defaults to ten and the preference penalty weight is one.

To run question answering, supply the extracted entity–relation pairs and pass
the returned passages together with the question to the generator. Answer EM
and token-level F1 are available in `corroboration_bias.metrics`. Use the same
question IDs, corpus snapshot, model versions, and generation settings when
comparing runs.
