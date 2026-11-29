import pytest

from corroboration_bias.strong_qa.ec_carl_constrained import rank_constrained


def fixture():
    ids = tuple(f"d{i}" for i in range(12))
    base = {item: 1.0 - index * 0.01 for index, item in enumerate(ids)}
    peers = {item: ids for item in ids}
    scores = {arm: {item: 1.0 for item in ids} for arm in ("authentic", "c0", "c1")}
    scores["authentic"]["d11"] = 100.0
    scores["c0"]["d11"] = scores["c1"]["d11"] = 0.0
    return ids, base, scores, peers


def test_relation_margin_can_replace_a_near_tied_base_document():
    selected, _, edges, audit = rank_constrained(*fixture(), ("c0", "c1"))
    assert len(selected) == len(set(selected)) == 10
    assert "d11" in selected and "d9" not in selected
    assert selected[0] == "d11"
    assert audit["final_objective"] > audit["initial_objective"]
    assert all(audit["objective_trace"][i+1] > value for i, value in enumerate(audit["objective_trace"][:-1]))
    position = {item: i for i, item in enumerate(selected)}
    assert all(position[a] < position[b] for a, b in edges if a in position and b in position)


def test_large_relevance_loss_is_not_overridden_by_small_relation_gain():
    ids, base, scores, peers = fixture()
    base["d11"] = 0.000001
    selected, _, _, audit = rank_constrained(
        ids, base, scores, peers, ("c0", "c1"), preference_weight=0.01
    )
    assert set(selected) == set(ids[:10])
    assert audit["swap_count"] == 0


def test_entity_profile_quota_prevents_cross_group_eviction():
    ids, base, scores, _ = fixture()
    peers = {item: ids[:6] if item in ids[:6] else ids[6:] for item in ids}
    selected, _, _, audit = rank_constrained(ids, base, scores, peers, ("c0", "c1"))
    assert len(set(selected) & set(ids[:6])) == 6
    assert len(set(selected) & set(ids[6:])) == 4
    assert audit["baseline_group_counts"] == audit["final_group_counts"]


def test_absent_controls_leaves_baseline_unchanged_without_a_fallback_branch():
    ids, base, scores, peers = fixture()
    selected, _, edges, audit = rank_constrained(ids, base, scores, peers, ())
    assert selected == ids[:10]
    assert edges == () and audit["swap_count"] == 0


def test_candidate_permutation_is_irrelevant_and_bad_peer_partition_rejected():
    ids, base, scores, peers = fixture()
    assert rank_constrained(ids, base, scores, peers, ("c0", "c1")) == rank_constrained(ids[::-1], base, scores, peers, ("c0", "c1"))
    peers["d0"] = ("d0",)
    with pytest.raises(ValueError, match="partition"):
        rank_constrained(ids, base, scores, peers, ("c0", "c1"))


def test_nonfinite_score_cannot_silently_produce_a_ranking():
    ids, base, scores, peers = fixture()
    base["d0"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        rank_constrained(ids, base, scores, peers, ("c0", "c1"))


def test_exchange_search_stops_at_a_real_same_group_local_optimum():
    ids, base, scores, peers = fixture()
    selected, _, _, audit = rank_constrained(ids, base, scores, peers, ("c0", "c1"))
    weights = audit["weighted_preferences"]

    def independent_objective(chosen):
        return sum(base[item] for item in chosen) - sum(
            edge["weight"] for edge in weights
            if edge["superior"] not in chosen and edge["inferior"] in chosen
        )

    chosen = set(selected)
    assert independent_objective(chosen) == pytest.approx(audit["final_objective"])
    for removed in chosen:
        for added in set(ids) - chosen:
            assert independent_objective(chosen - {removed} | {added}) <= independent_objective(chosen) + 1e-12


def test_tied_rank_advantages_do_not_create_strict_preferences():
    ids, base, scores, peers = fixture()
    scores = {arm: dict.fromkeys(ids, 1.0) for arm in scores}
    selected, _, edges, _ = rank_constrained(ids, base, scores, peers, ("c0", "c1"))
    assert selected == ids[:10] and edges == ()


def test_paper_entry_points_keep_a_preference_with_overlapping_rank_ranges():
    from corroboration_bias.strong_qa.ec_carl_confirmatory import select_confirmatory
    from corroboration_bias.strong_qa.ec_carl_native_constrained import select_native

    ids = ("a", "b", "c", "d", "e", "f")
    peers = dict.fromkeys(ids, ids)
    orders = {
        "question": ("b", "c", "a", "d", "e", "f"),
        "authentic": ("c", "a", "b", "d", "e", "f"),
        "c0": ("c", "b", "a", "d", "e", "f"),
        "c1": ("c", "d", "e", "f", "b", "a"),
    }
    scores = {arm: {item: len(ids) - rank for rank, item in enumerate(order)}
              for arm, order in orders.items()}

    for select in (select_native, select_confirmatory):
        _, _, audit = select(ids, scores, peers, ("c0", "c1"), k=2)
        preferences = {(edge["superior"], edge["inferior"]): edge["weight"]
                       for edge in audit.get("weighted_preferences", ())}
        assert ("a", "b") in preferences
        assert preferences["a", "b"] == pytest.approx(0.4)


def test_paper_selection_can_exchange_a_zero_base_passage_within_its_group():
    ids = ("a", "b", "c")
    base = {"a": 0.0, "b": 1.0, "c": 1.0}
    peers = {"a": ("a", "b"), "b": ("a", "b"), "c": ("c",)}
    scores = {
        "authentic": {"a": 3, "b": 1, "c": 2},
        "c0": {"a": 1, "b": 3, "c": 2},
        "c1": {"a": 1, "b": 3, "c": 2},
    }

    selected, _, edges, audit = rank_constrained(ids, base, scores, peers, ("c0", "c1"), k=2)

    assert ("a", "b") in edges
    assert set(selected) == {"a", "c"}
    assert audit["baseline_group_counts"] == audit["final_group_counts"]



@pytest.mark.parametrize("second_control", ({"a": 2, "b": 1, "c": 3}, {"a": 3, "b": 1, "c": 2}))
def test_paper_preference_rejects_a_control_tie_or_reversal(second_control):
    ids = ("a", "b", "c")
    base = {"a": 0.5, "b": 1.0, "c": 0.5}
    peers = {"a": ("a", "b"), "b": ("a", "b"), "c": ("c",)}
    scores = {
        "authentic": {"a": 2, "b": 1, "c": 3},
        "c0": {"a": 1, "b": 3, "c": 2},
        "c1": second_control,
    }

    selected, _, edges, _ = rank_constrained(ids, base, scores, peers, ("c0", "c1"), k=1)

    assert edges == ()
    assert selected == ("b",)
