from pathlib import Path

import pytest
from pydantic import ValidationError

from preference_lab.data import load_jsonl, split_by_prompt
from preference_lab.schemas import PreferenceExample


def test_load_sample_data() -> None:
    examples = load_jsonl("data/sample_preferences.jsonl")
    assert len(examples) == 24
    assert examples[0].chosen != examples[0].rejected

def test_split_returns_all_examples_and_prevents_leakage() -> None:
    examples = load_jsonl("data/sample_preferences.jsonl")
    train, val = split_by_prompt(examples, validation_ratio=0.25, seed=42)
    assert len(train) + len(val) == len(examples)
    assert len(train) > 0
    assert len(val) > 0

    # Ensure zero prompt leakage between train and val
    train_prompts = {ex.prompt for ex in train}
    val_prompts = {ex.prompt for ex in val}
    assert train_prompts.isdisjoint(val_prompts)

def test_split_deterministic() -> None:
    examples = load_jsonl("data/sample_preferences.jsonl")
    train1, val1 = split_by_prompt(examples, validation_ratio=0.3, seed=123)
    train2, val2 = split_by_prompt(examples, validation_ratio=0.3, seed=123)
    assert [ex.prompt for ex in train1] == [ex.prompt for ex in train2]
    assert [ex.prompt for ex in val1] == [ex.prompt for ex in val2]

def test_schema_rejects_identical_or_near_duplicate(tmp_path: Path) -> None:
    # Identical with whitespace and casing difference
    with pytest.raises(ValidationError):
        PreferenceExample(prompt="Hi", chosen="Hello world! ", rejected=" hello world!")

    # Near duplicate (> 98% similar)
    with pytest.raises(ValidationError):
        PreferenceExample(
            prompt="Question",
            chosen="This is a very long response explaining transformers in detail.",
            rejected="This is a very long response explaining transformers in detail!",
        )

def test_load_jsonl_line_numbered_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text(
        '{"prompt": "p1", "chosen": "c1", "rejected": "r1"}\n'
        '{"prompt": "p2", INVALID JSON}\n'
        '{"prompt": "p3", "chosen": "c3", "rejected": "r3"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Line 2"):
        load_jsonl(bad_file, strict=True)

    # In non-strict mode, bad line should be skipped
    loaded = load_jsonl(bad_file, strict=False)
    assert len(loaded) == 2
    assert loaded[0].prompt == "p1"
    assert loaded[1].prompt == "p3"

