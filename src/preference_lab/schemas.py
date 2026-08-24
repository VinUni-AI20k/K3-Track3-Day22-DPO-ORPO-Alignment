from __future__ import annotations

import difflib
from typing import Any

from pydantic import BaseModel, Field, field_validator


class PreferenceExample(BaseModel):
    """One preference pair for DPO/ORPO-style alignment."""
    prompt: str = Field(min_length=1)
    chosen: str = Field(min_length=1)
    rejected: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("prompt", "chosen", "rejected")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("rejected")
    @classmethod
    def chosen_and_rejected_must_differ(cls, rejected: str, info: Any) -> str:
        chosen = info.data.get("chosen")
        if chosen is None:
            return rejected

        chosen_norm = chosen.strip().lower()
        rejected_norm = rejected.strip().lower()

        if chosen_norm == rejected_norm:
            raise ValueError("chosen and rejected must differ (identical after trimming/case normalization)")

        # Check near duplicates if both responses have meaningful length (> 10 characters)
        if len(chosen_norm) > 10 and len(rejected_norm) > 10:
            similarity = difflib.SequenceMatcher(None, chosen_norm, rejected_norm).ratio()
            if similarity >= 0.98:
                raise ValueError(f"chosen and rejected are near duplicates (similarity {similarity:.2f} >= 0.98)")

        return rejected

