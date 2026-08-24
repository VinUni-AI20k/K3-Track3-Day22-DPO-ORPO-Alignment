from __future__ import annotations

import json
from pathlib import Path

from .schemas import PreferenceExample


def pairwise_accuracy(examples: list[PreferenceExample], chosen_scores: list[float], rejected_scores: list[float]) -> float:
    """Return fraction where chosen score is greater than rejected score.

    IMPLEMENTED: validate lengths and handle ties explicitly.
    """
    if not examples:
        return 0.0

    # Validate lengths
    if len(examples) != len(chosen_scores) or len(examples) != len(rejected_scores):
        raise ValueError(
            f"Length mismatch: {len(examples)} examples, "
            f"{len(chosen_scores)} chosen_scores, {len(rejected_scores)} rejected_scores"
        )

    wins = sum(c > r for c, r in zip(chosen_scores, rejected_scores))
    ties = sum(c == r for c, r in zip(chosen_scores, rejected_scores))

    # Handle ties: exclude from denominator
    non_tie_count = len(examples) - ties
    if non_tie_count == 0:
        return 0.0  # All ties

    return wins / non_tie_count

def write_metrics(metrics: dict[str, float], output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    out = path / "metrics.json"
    out.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return out
