from __future__ import annotations

import json
from pathlib import Path

from .schemas import PreferenceExample


def load_jsonl(path: str | Path) -> list[PreferenceExample]:
    """Load preference examples from JSONL.

    IMPLEMENTED: line-numbered errors, duplicate prompt checks.
    """
    import pydantic
    examples: list[PreferenceExample] = []
    seen_prompts: set[str] = set()
    duplicates: list[int] = []

    with Path(path).open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                prompt_key = data.get("prompt", "").strip()

                # Check for duplicate prompts
                if prompt_key in seen_prompts:
                    duplicates.append(line_num)
                seen_prompts.add(prompt_key)

                examples.append(PreferenceExample.model_validate(data))
            except json.JSONDecodeError as e:
                raise ValueError(f"Line {line_num}: JSON decode error - {e}")
            except pydantic.ValidationError as e:
                raise ValueError(f"Line {line_num}: Validation error - {e}")

    if duplicates:
        print(f"Warning: Found duplicate prompts at lines: {duplicates}")

    return examples

def split_by_prompt(examples: list[PreferenceExample], validation_ratio: float = 0.2) -> tuple[list[PreferenceExample], list[PreferenceExample]]:
    """Split examples by prompt to avoid leakage.

    IMPLEMENTED: deterministic shuffling by seed and grouping by prompt.
    """
    import random

    # Group examples by prompt
    prompt_to_examples: dict[str, list[PreferenceExample]] = {}
    for ex in examples:
        if ex.prompt not in prompt_to_examples:
            prompt_to_examples[ex.prompt] = []
        prompt_to_examples[ex.prompt].append(ex)

    # Get unique prompts and shuffle deterministically
    prompts = list(prompt_to_examples.keys())
    random.seed(42)
    random.shuffle(prompts)

    # Split by prompt (not by row) to avoid leakage
    cut = max(1, int(len(prompts) * (1 - validation_ratio)))
    train_prompts = set(prompts[:cut])

    train: list[PreferenceExample] = []
    val: list[PreferenceExample] = []

    for ex in examples:
        if ex.prompt in train_prompts:
            train.append(ex)
        else:
            val.append(ex)

    return train, val
