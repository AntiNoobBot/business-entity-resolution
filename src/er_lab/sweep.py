"""Evaluate a grid of decision thresholds on labelled, scored candidate pairs."""
from collections.abc import Iterable, Mapping, Set
import csv
import math
from pathlib import Path

from .metrics import evaluate
from .selection import ScoredPair, select_pairs


def read_scored_pairs(path: str | Path) -> list[ScoredPair]:
    """Read a three-column TSV; repeated pairs are allowed across retrieval channels."""
    pairs = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(reader, None) != ["source1_entity_id", "target_entity_id", "score"]:
            raise ValueError("Expected columns source1_entity_id, target_entity_id and score")
        for line, row in enumerate(reader, start=2):
            if len(row) != 3:
                raise ValueError(f"Line {line}: expected exactly three tab-separated columns")
            source, target, raw_score = row
            if (not source.startswith("S1-") or not target.startswith(("S2-", "S3-"))
                    or any(len(value) <= 3 or value != value.strip() for value in (source, target))
                    or "," in source or "," in target):
                raise ValueError(f"Line {line}: invalid source or target identifier")
            try:
                score = float(raw_score)
            except ValueError as exc:
                raise ValueError(f"Line {line}: invalid score") from exc
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Line {line}: score must lie in [0, 1]")
            pairs.append(ScoredPair(source, target, score))
    return pairs


def sweep_thresholds(
    truth: Mapping[str, Set[str]],
    pairs: Iterable[ScoredPair],
    thresholds: Iterable[float],
    *,
    one_owner: bool = True,
) -> dict:
    """Return sorted threshold metrics and the best measured development threshold.

    Reuse the same candidate universe at every threshold. Ties in macro F0.5
    favor the higher threshold. This is an in-memory development tool, not
    a held-out evaluation or a large-scale batch scorer.
    """
    grid = list(thresholds)
    if not grid or any(not math.isfinite(t) or not 0 <= t <= 1 for t in grid):
        raise ValueError("Provide at least one finite threshold in [0, 1]")
    if not truth:
        raise ValueError("truth must contain at least one entity")

    pairs = list(pairs)
    candidates = {key: set() for key in truth}
    for pair in pairs:
        if pair.s1_id not in candidates:
            raise ValueError("Scored pair contains an unknown S1 identifier")
        candidates[pair.s1_id].add(pair.rec_id)

    results = []
    for threshold in sorted(set(grid)):
        predictions = select_pairs(truth, pairs, threshold, one_owner=one_owner)
        results.append({"threshold": threshold, **evaluate(truth, predictions, candidates)})
    best = max(results, key=lambda row: (row["macro_f0_5"], row["threshold"]))
    return {
        "scope": "development threshold comparison; verify on separate held-out data",
        "one_owner": one_owner,
        "best_threshold": best["threshold"],
        "results": results,
    }
