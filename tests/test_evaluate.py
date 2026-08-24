import pytest

from preference_lab.evaluate import pairwise_accuracy
from preference_lab.schemas import PreferenceExample


def test_pairwise_accuracy_basic() -> None:
    """Test pairwise accuracy with correct preferences."""
    examples = [PreferenceExample(prompt="p", chosen="a", rejected="b")]
    assert pairwise_accuracy(examples, [2.0], [1.0]) == 1.0


def test_pairwise_accuracy_length_mismatch() -> None:
    """Test that length mismatch raises ValueError."""
    examples = [PreferenceExample(prompt="p", chosen="a", rejected="b")]
    with pytest.raises(ValueError, match="Length mismatch"):
        pairwise_accuracy(examples, [1.0], [2.0, 3.0])


def test_pairwise_accuracy_ties_handled() -> None:
    """Test that ties are excluded from denominator."""
    examples = [
        PreferenceExample(prompt="p1", chosen="a", rejected="b"),
        PreferenceExample(prompt="p2", chosen="c", rejected="d"),
    ]
    # First: chosen > rejected (win), Second: tie
    # Ties excluded -> 1 win / 1 non-tie = 1.0
    result = pairwise_accuracy(examples, [2.0, 1.0], [1.0, 1.0])
    assert result == 1.0


def test_pairwise_accuracy_all_ties() -> None:
    """Test that all ties returns 0.0."""
    examples = [
        PreferenceExample(prompt="p1", chosen="a", rejected="b"),
        PreferenceExample(prompt="p2", chosen="c", rejected="d"),
    ]
    result = pairwise_accuracy(examples, [1.0, 1.0], [1.0, 1.0])
    assert result == 0.0
