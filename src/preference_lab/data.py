from __future__ import annotations

import json
import logging
import random
import re
from collections import defaultdict
from pathlib import Path

from .schemas import PreferenceExample

logger = logging.getLogger(__name__)

# PII patterns: Email, US/VN phone numbers, OpenAI/GitHub style API tokens
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_REGEX = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
API_KEY_REGEX = re.compile(r"\b(?:sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}|AKIA[0-9A-Z]{16})\b")


def detect_pii(text: str) -> list[str]:
    """Detect potential PII or leaked API keys in a text string."""
    findings: list[str] = []
    if EMAIL_REGEX.search(text):
        findings.append("email")
    if PHONE_REGEX.search(text):
        findings.append("phone_number")
    if API_KEY_REGEX.search(text):
        findings.append("api_key")
    return findings


def load_jsonl(
    path: str | Path,
    strict: bool = True,
    check_duplicates: bool = True,
    warn_pii: bool = True,
) -> list[PreferenceExample]:
    """Load preference examples from JSONL.

    Args:
        path: Path to the JSONL file.
        strict: If True, raises ValueError on parsing/validation error with line number.
                If False, logs a warning and skips the faulty line.
        check_duplicates: If True, logs a warning when duplicate prompts are found.
        warn_pii: If True, logs a warning if potential PII or credentials are detected.

    Returns:
        List of loaded PreferenceExample objects.
    """
    examples: list[PreferenceExample] = []
    seen_prompts: set[str] = set()
    filepath = Path(path)

    if not filepath.is_file():
        raise FileNotFoundError(f"File not found: {filepath}")

    with filepath.open("r", encoding="utf-8") as f:
        for line_number, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                err_msg = f"Line {line_number}: Invalid JSON format in {filepath.name} - {exc}"
                if strict:
                    raise ValueError(err_msg) from exc
                logger.warning(err_msg)
                continue

            if not isinstance(data, dict):
                err_msg = f"Line {line_number}: Expected JSON object (dict), got {type(data).__name__}"
                if strict:
                    raise ValueError(err_msg)
                logger.warning(err_msg)
                continue

            try:
                example = PreferenceExample.model_validate(data)
            except Exception as exc:
                err_msg = f"Line {line_number}: Schema validation failed - {exc}"
                if strict:
                    raise ValueError(err_msg) from exc
                logger.warning(err_msg)
                continue

            # Duplicate prompt checking
            if check_duplicates and example.prompt in seen_prompts:
                logger.warning(f"Line {line_number}: Duplicate prompt encountered: '{example.prompt[:50]}...'")
            seen_prompts.add(example.prompt)

            # Optional PII guardrails
            if warn_pii:
                for field_name, text in (
                    ("prompt", example.prompt),
                    ("chosen", example.chosen),
                    ("rejected", example.rejected),
                ):
                    detected = detect_pii(text)
                    if detected:
                        logger.warning(
                            f"Line {line_number}: Potential PII detected ({', '.join(detected)}) in field '{field_name}'"
                        )

            examples.append(example)

    return examples


def split_by_prompt(
    examples: list[PreferenceExample],
    validation_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[PreferenceExample], list[PreferenceExample]]:
    """Split examples by prompt to avoid data leakage between train and validation sets.

    Groups examples by prompt, shuffles the unique prompts deterministically using the seed,
    and splits them based on validation_ratio.

    Args:
        examples: List of PreferenceExample items to split.
        validation_ratio: Proportion of unique prompts for the validation set (between 0.0 and 1.0).
        seed: Random seed for deterministic shuffling.

    Returns:
        Tuple of (train_examples, val_examples).
    """
    if not examples:
        return [], []

    if not (0.0 <= validation_ratio <= 1.0):
        raise ValueError(f"validation_ratio must be between 0.0 and 1.0, got {validation_ratio}")

    # Group examples by prompt
    prompt_groups: dict[str, list[PreferenceExample]] = defaultdict(list)
    for ex in examples:
        prompt_groups[ex.prompt].append(ex)

    unique_prompts = list(prompt_groups.keys())
    rng = random.Random(seed)
    rng.shuffle(unique_prompts)

    num_val_prompts = int(len(unique_prompts) * validation_ratio)
    # Ensure at least 1 in val if validation_ratio > 0 and multiple prompts exist
    if validation_ratio > 0.0 and num_val_prompts == 0 and len(unique_prompts) > 1:
        num_val_prompts = 1

    val_prompts = set(unique_prompts[:num_val_prompts])

    train_examples: list[PreferenceExample] = []
    val_examples: list[PreferenceExample] = []

    for prompt, group in prompt_groups.items():
        if prompt in val_prompts:
            val_examples.extend(group)
        else:
            train_examples.extend(group)

    return train_examples, val_examples

