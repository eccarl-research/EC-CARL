"""Entity-profile-constrained relational preference fusion.

Single-exchange ascent returns a local optimum while preserving the initial
selection count of each candidate group.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from typing import Mapping, Sequence

def _ranks(ids, scores):
    """Return descending competition ranks, with equal scores sharing a rank."""
    ranks = {}
    previous_score = None
    for position, item in enumerate(sorted(ids, key=lambda item: (-scores.get(item, 0.0), item)), 1):
        score = scores.get(item, 0.0)
        if position == 1 or score != previous_score:
            rank = position
        ranks[item] = rank
        previous_score = score
    return ranks


def _calibration_signals(ids, groups, scores, controls, calibration, contrast):
    use_controls = contrast != "target_only"
    controls = tuple(dict.fromkeys(controls)) if use_controls else ()
    if "authentic" not in scores or any(control not in scores for control in controls):
        raise ValueError("target or control arm missing from relation scores")

    signals, scales, rows = {}, {}, {}
    populations = (ids,) if calibration == "global" else sorted(set(groups.values()))
    target_scores = scores["authentic"]
    for population in populations:
        target_ranks = _ranks(population, target_scores)
        control_ranks = [_ranks(population, scores[control]) for control in controls]
        scale = max(1, len(population) - 1)
        for item in population:
            rank = target_ranks[item]
            ranks_under_controls = tuple(ranks[item] for ranks in control_ranks)
            if len(population) < 2:
                signals[item] = ()
            elif not use_controls:
                signals[item] = (len(population) - rank,)
            elif len(controls) < 2:
                signals[item] = ()
            elif contrast == "raw_scores":
                signals[item] = tuple(target_scores.get(item, 0.0) - scores[control].get(item, 0.0)
                                      for control in controls)
            else:
                signals[item] = tuple(other - rank for other in ranks_under_controls)
            scales[item] = scale
            rows[item] = {"target_rank": rank, "control_ranks": ranks_under_controls}
        if contrast == "raw_scores":
            scale = max((abs(gap) for item in population for gap in signals[item]), default=0.0) or 1.0
            for item in population:
                scales[item] = scale

    for item in ids:
        rows[item]["advantages"] = tuple(gap / scales[item] for gap in signals[item])
    return signals, scales, rows


def rank_constrained(
    ids: Sequence[str], base_scores: Mapping[str, float],
    relation_scores: Mapping[str, Mapping[str, float]],
    peers: Mapping[str, Sequence[str]], controls: Sequence[str], *,
    k: int = 10, preference_weight: float = 1.0,
    calibration: str = "global", contrast: str = "controls", constrained: bool = True,
) -> tuple[tuple[str, ...], tuple[dict, ...], tuple[tuple[str, str], ...], dict]:
    """Select evidence using shared-pool rank contrasts and within-group preferences.

    A pair is preferred only when its rank advantage is strictly larger for
    every valid control. The mean gap is charged when the inferior passage is
    selected without its preferred counterpart. Exchanges preserve the initial
    count of selected passages in each group.
    """
    ids = tuple(sorted(ids))
    if k < 1 or len(ids) != len(set(ids)):
        raise ValueError("positive K and unique candidate IDs required")
    if set(ids) - base_scores.keys():
        raise ValueError("base scores missing candidate IDs")
    if any(not math.isfinite(float(v)) for v in base_scores.values()) or any(
        not math.isfinite(float(v)) for values in relation_scores.values() for v in values.values()
    ):
        raise ValueError("scores must be finite")
    if not math.isfinite(preference_weight) or preference_weight < 0:
        raise ValueError("preference weight must be finite and nonnegative")
    if calibration not in ("entity", "global") or contrast not in ("controls", "target_only", "raw_scores"):
        raise ValueError("unknown calibration or contrast")

    pool = set(ids)
    groups = {item: tuple(sorted(set(peers.get(item, ())) & pool)) for item in ids}
    if any(item not in group or any(groups[peer] != group for peer in group) for item, group in groups.items()):
        raise ValueError("peers must form an entity-profile partition")
    base_order = sorted(ids, key=lambda item: (-base_scores[item], item))
    reference = tuple(item for item in base_order if base_scores[item] > 0)[:k]
    base_scale = max((float(base_scores[item]) for item in reference), default=1.0)
    relevance = {item: float(base_scores[item]) / base_scale for item in ids}

    signals, scales, rows_by_id = _calibration_signals(
        ids, groups, relation_scores, controls, calibration, contrast
    )
    for rank, item in enumerate(base_order, 1):
        rows_by_id[item].update(chunk_id=item, base=float(base_scores[item]), base_rank=rank)
    weights = {}
    for left in ids:
        if not signals[left]:
            continue
        for right in groups[left]:
            differences = tuple(a - b for a, b in zip(signals[left], signals[right], strict=True))
            if all(gap > 0 for gap in differences):
                weights[left, right] = math.fsum(gap / scales[left] for gap in differences) / len(differences)
    incident = defaultdict(list)
    for (left, right), weight in sorted(weights.items()):
        incident[left].append((left, right, weight))
        incident[right].append((left, right, weight))

    def objective(selected):
        return sum(relevance[item] for item in sorted(selected)) - preference_weight * sum(
            weight for (left, right), weight in sorted(weights.items()) if left not in selected and right in selected
        )

    selected = set(reference)
    trace = [objective(selected)]
    swaps = []
    while constrained:
        best = None
        for removed in sorted(selected):
            for added in groups[removed]:
                if added in selected:
                    continue
                affected = {(left, right): weight for left, right, weight in incident[removed] + incident[added]}
                before = sum(weight for (left, right), weight in affected.items() if left not in selected and right in selected)
                after_set = selected - {removed} | {added}
                after = sum(weight for (left, right), weight in affected.items() if left not in after_set and right in after_set)
                gain = relevance[added] - relevance[removed] + preference_weight * (before - after)
                if gain > 1e-12:
                    choice = (-gain, -relevance[added], added, removed)
                    if best is None or choice < best:
                        best = choice
        if best is None:
            break
        gain, _, added, removed = best
        selected.remove(removed)
        selected.add(added)
        value = objective(selected)
        if value <= trace[-1] + 1e-12:
            raise ValueError("exchange failed monotonic objective invariant")
        trace.append(value)
        swaps.append({"removed": removed, "added": added, "gain": -gain})

    vertices = selected if constrained else set(ids)
    outgoing = defaultdict(list)
    indegree = dict.fromkeys(vertices, 0)
    for left, right in sorted(weights):
        if left in vertices and right in vertices:
            outgoing[left].append(right)
            indegree[right] += 1
    ready = [(-base_scores[item], item) for item in vertices if indegree[item] == 0]
    heapq.heapify(ready)
    ordered = []
    while ready:
        _, item = heapq.heappop(ready)
        ordered.append(item)
        for successor in sorted(outgoing[item]):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                heapq.heappush(ready, (-base_scores[successor], successor))
    if len(ordered) != len(vertices):
        raise ValueError("selected preference graph has a cycle")
    chosen = tuple(ordered[:len(reference)])
    for rank, item in enumerate(ordered, 1):
        rows_by_id[item]["final_rank"] = rank
    baseline_counts = Counter(groups[item] for item in reference)
    final_counts = Counter(groups[item] for item in chosen)
    if constrained and baseline_counts != final_counts:
        raise ValueError("entity-profile quota violated")
    counts = lambda counter: [{"group": list(group), "count": value} for group, value in sorted(counter.items())]
    audit = {
        "initial_objective": trace[0], "final_objective": objective(chosen),
        "objective_trace": trace, "swap_count": len(swaps), "swaps": swaps,
        "baseline_group_counts": counts(baseline_counts), "final_group_counts": counts(final_counts),
        "preference_weight": preference_weight, "calibration": calibration, "contrast": contrast,
        "local_optimum_only": constrained,
        "weighted_preferences": [{"superior": left, "inferior": right, "weight": weight}
                                 for (left, right), weight in sorted(weights.items())],
    }
    return chosen, tuple(rows_by_id[item] for item in sorted(rows_by_id)), tuple(sorted(weights)), audit
