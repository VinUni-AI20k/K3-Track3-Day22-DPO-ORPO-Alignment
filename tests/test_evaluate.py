import json
from pathlib import Path

import pytest

from preference_lab.evaluate import evaluate_dataset, pairwise_accuracy, write_metrics
from preference_lab.schemas import PreferenceExample


def test_pairwise_accuracy_basic() -> None:
    examples = [
        PreferenceExample(prompt="p1", chosen="a", rejected="b"),
        PreferenceExample(prompt="p2", chosen="c", rejected="d"),
    ]
    # Both correct
    assert pairwise_accuracy(examples, [2.0, 3.0], [1.0, 2.0]) == 1.0
    # One correct, one wrong
    assert pairwise_accuracy(examples, [2.0, 1.0], [1.0, 2.0]) == 0.5
    # Both wrong
    assert pairwise_accuracy(examples, [0.0, 1.0], [1.0, 2.0]) == 0.0


def test_pairwise_accuracy_ties() -> None:
    examples = [
        PreferenceExample(prompt="p1", chosen="a", rejected="b"),
        PreferenceExample(prompt="p2", chosen="c", rejected="d"),
    ]
    # One win, one tie
    assert pairwise_accuracy(examples, [2.0, 1.5], [1.0, 1.5], tie_weight=0.5) == 0.75


def test_pairwise_accuracy_empty_and_mismatch() -> None:
    assert pairwise_accuracy([], [], []) == 0.0

    examples = [PreferenceExample(prompt="p1", chosen="a", rejected="b")]
    with pytest.raises(ValueError, match="Length mismatch"):
        pairwise_accuracy(examples, [1.0, 2.0], [1.0])


def test_evaluate_dataset_and_write_metrics(tmp_path: Path) -> None:
    examples = [
        PreferenceExample(prompt="What is ML?", chosen="Machine learning is a field of AI.", rejected="ML is magic."),
        PreferenceExample(prompt="What is Python?", chosen="Python is a programming language.", rejected="Python is a snake."),
    ]
    metrics = evaluate_dataset(examples)
    assert "pairwise_accuracy" in metrics
    assert "mean_chosen_score" in metrics
    assert "mean_rejected_score" in metrics
    assert metrics["total_examples"] == 2.0

    out_file = write_metrics(metrics, tmp_path)
    assert out_file.exists()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["total_examples"] == 2.0


def test_regression_prompts_evaluation() -> None:
    from preference_lab.data import load_jsonl
    regression_path = Path("data/regression_preferences.jsonl")
    if regression_path.exists():
        examples = load_jsonl(regression_path)
        assert len(examples) == 4
        metrics = evaluate_dataset(examples)
        assert metrics["pairwise_accuracy"] >= 0.75


