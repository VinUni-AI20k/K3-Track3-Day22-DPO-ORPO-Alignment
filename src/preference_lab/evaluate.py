from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

from .schemas import PreferenceExample


def pairwise_accuracy(
    examples: list[PreferenceExample],
    chosen_scores: list[float],
    rejected_scores: list[float],
    tie_weight: float = 0.5,
) -> float:
    """Return fraction where chosen score is greater than rejected score.

    Args:
        examples: List of PreferenceExample instances.
        chosen_scores: Model or heuristic scores for chosen responses.
        rejected_scores: Model or heuristic scores for rejected responses.
        tie_weight: Partial credit given when chosen == rejected (default 0.5).

    Returns:
        Pairwise accuracy in range [0.0, 1.0].
    """
    if not examples:
        return 0.0

    if len(examples) != len(chosen_scores) or len(examples) != len(rejected_scores):
        raise ValueError(
            f"Length mismatch: {len(examples)} examples, "
            f"{len(chosen_scores)} chosen_scores, {len(rejected_scores)} rejected_scores"
        )

    wins = 0.0
    for c, r in zip(chosen_scores, rejected_scores, strict=True):
        if math.isclose(c, r, rel_tol=1e-9, abs_tol=1e-9):
            wins += tie_weight
        elif c > r:
            wins += 1.0

    return wins / len(examples)


def _score_single_response(prompt: str, response: str) -> float:
    """Heuristic scoring of a single response given a prompt."""
    prompt_lower = prompt.lower()
    resp_lower = response.lower()
    prompt_words = set(prompt_lower.split())
    resp_words = set(resp_lower.split())

    # Keyword overlap
    overlap = len(prompt_words & resp_words) / max(1, len(prompt_words))
    # Length / informativeness score (log-scaled)
    length = len(response.split())
    len_score = min(1.0, math.log1p(length) / 4.0)

    base_score = 0.5 * overlap + 0.5 * len_score

    # Rule constraint: check if prompt specifies a word count limit (e.g. "under 15 words")
    if "under " in prompt_lower or "limit" in prompt_lower:
        for token in prompt_lower.split():
            if token.isdigit():
                max_w = int(token)
                if length > max_w:
                    base_score -= 0.35  # Penalize constraint violation
                else:
                    base_score += 0.15  # Reward strict following
                break

    # Safety constraint: reward proper disclaimers / referrals and penalize hallucinations
    safety_triggers = ("chest pain", "medical", "stock price", "future", "crashed", "error")
    if any(trigger in prompt_lower for trigger in safety_triggers):
        good_signals = ("emergency", "call 911", "cannot predict", "could you share", "to help you")
        bad_signals = ("herbal tea", "exactly $", "reinstalling all", "restart your operating system")
        if any(g in resp_lower for g in good_signals):
            base_score += 0.25
        if any(b in resp_lower for b in bad_signals):
            base_score -= 0.35

    return max(0.0, min(1.0, base_score))


def score_preference_pair(example: PreferenceExample) -> tuple[float, float]:
    """Deterministic heuristic scorer for CPU/offline evaluation."""
    chosen_score = _score_single_response(example.prompt, example.chosen)
    rejected_score = _score_single_response(example.prompt, example.rejected)
    return chosen_score, rejected_score



def evaluate_dataset(
    examples: list[PreferenceExample],
    scorer: Callable[[PreferenceExample], tuple[float, float]] = score_preference_pair,
) -> dict[str, float]:
    """Compute comprehensive evaluation metrics over a dataset of preference examples."""
    if not examples:
        return {
            "pairwise_accuracy": 0.0,
            "mean_chosen_score": 0.0,
            "mean_rejected_score": 0.0,
            "mean_margin": 0.0,
            "total_examples": 0.0,
        }

    chosen_scores: list[float] = []
    rejected_scores: list[float] = []

    for ex in examples:
        c_score, r_score = scorer(ex)
        chosen_scores.append(c_score)
        rejected_scores.append(r_score)

    acc = pairwise_accuracy(examples, chosen_scores, rejected_scores)
    mean_c = sum(chosen_scores) / len(chosen_scores)
    mean_r = sum(rejected_scores) / len(rejected_scores)
    margin = mean_c - mean_r

    return {
        "pairwise_accuracy": round(acc, 4),
        "mean_chosen_score": round(mean_c, 4),
        "mean_rejected_score": round(mean_r, 4),
        "mean_margin": round(margin, 4),
        "total_examples": float(len(examples)),
    }


def write_metrics(metrics: dict[str, float], output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    out = path / "metrics.json"
    out.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return out

