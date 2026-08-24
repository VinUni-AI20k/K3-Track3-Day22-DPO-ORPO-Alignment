from pathlib import Path

import pytest

from preference_lab.data import load_jsonl, split_by_prompt


def test_load_sample_data() -> None:
    """Test loading the sample dataset."""
    examples = load_jsonl("data/sample_preferences.jsonl")
    assert len(examples) == 24
    assert examples[0].chosen != examples[0].rejected


def test_error_message_includes_line_number(tmp_path: Path) -> None:
    """Test that JSON errors include line number."""
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '{"prompt":"a","chosen":"b","rejected":"c"}\n{oops\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="2"):
        load_jsonl(bad)


def test_split_has_no_prompt_leakage() -> None:
    """Test that train/val split has no prompt leakage."""
    examples = load_jsonl("data/sample_preferences.jsonl")
    train, val = split_by_prompt(examples, validation_ratio=0.5)
    assert len(train) + len(val) == len(examples)
    # No prompts should appear in both splits
    assert not ({e.prompt for e in train} & {e.prompt for e in val})


def test_split_returns_all_examples() -> None:
    """Test that split returns all examples."""
    examples = load_jsonl("data/sample_preferences.jsonl")
    train, val = split_by_prompt(examples, validation_ratio=0.2)
    assert len(train) + len(val) == len(examples)
