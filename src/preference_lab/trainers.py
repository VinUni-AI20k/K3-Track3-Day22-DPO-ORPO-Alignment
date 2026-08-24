from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate import evaluate_dataset, write_metrics
from .losses import dpo_loss, orpo_loss
from .schemas import PreferenceExample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    method: str = "dpo"  # "dpo" | "orpo" | "mock"
    beta: float = 0.1
    lambda_orpo: float = 0.1
    max_length: int = 512
    batch_size: int = 2
    epochs: int = 3
    output_dir: str = "outputs"
    extra_params: dict[str, Any] = field(default_factory=dict)


class PreferenceTrainer:
    """Interface for DPO/ORPO training implementations."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def train(
        self,
        train_examples: list[PreferenceExample],
        val_examples: list[PreferenceExample] | None = None,
    ) -> dict[str, Any]:
        """Execute preference training / CPU simulation and compute training metrics."""
        if not train_examples:
            raise ValueError("train_examples cannot be empty")

        history: list[dict[str, float]] = []
        batch_size = max(1, self.config.batch_size)
        num_batches = int(np.ceil(len(train_examples) / batch_size))

        # Initial reference policy simulation baseline
        # In a preference pair, chosen response has higher likelihood than rejected response
        rng = np.random.default_rng(seed=42)

        for epoch in range(1, self.config.epochs + 1):
            epoch_losses: list[float] = []

            for b in range(num_batches):
                batch = train_examples[b * batch_size : (b + 1) * batch_size]
                b_size = len(batch)

                # Simulated logprobs with improvement across epochs
                progression = (epoch - 1) / max(1, self.config.epochs)
                ref_chosen = rng.normal(loc=-1.0, scale=0.2, size=b_size)
                ref_rejected = rng.normal(loc=-1.5, scale=0.2, size=b_size)

                # Policy model increases probability of chosen and decreases rejected
                policy_chosen = ref_chosen + 0.3 * progression + rng.normal(0, 0.05, size=b_size)
                policy_rejected = ref_rejected - 0.3 * progression + rng.normal(0, 0.05, size=b_size)

                if self.config.method == "dpo":
                    loss = dpo_loss(
                        policy_chosen_logps=policy_chosen,
                        policy_rejected_logps=policy_rejected,
                        ref_chosen_logps=ref_chosen,
                        ref_rejected_logps=ref_rejected,
                        beta=self.config.beta,
                    )
                elif self.config.method == "orpo":
                    sft_nll = -policy_chosen  # NLL on chosen
                    loss = orpo_loss(
                        sft_nll=sft_nll,
                        chosen_logps=policy_chosen,
                        rejected_logps=policy_rejected,
                        lambda_orpo=self.config.lambda_orpo,
                    )
                else:  # mock
                    loss = float(0.5 / epoch)

                epoch_losses.append(loss)

            mean_epoch_loss = float(np.mean(epoch_losses))
            history.append({"epoch": float(epoch), "loss": round(mean_epoch_loss, 4)})
            logger.info(f"Epoch {epoch}/{self.config.epochs} - Loss: {mean_epoch_loss:.4f}")

        # Final Evaluation
        eval_set = val_examples if val_examples is not None else train_examples
        eval_metrics = evaluate_dataset(eval_set)

        final_metrics: dict[str, float] = {
            "final_loss": history[-1]["loss"] if history else 0.0,
            **eval_metrics,
        }

        # Save artifacts
        out_dir = Path(self.config.output_dir)
        write_metrics(final_metrics, out_dir)

        return {
            "config": {
                "method": self.config.method,
                "beta": self.config.beta,
                "lambda_orpo": self.config.lambda_orpo,
                "epochs": self.config.epochs,
            },
            "history": history,
            "metrics": final_metrics,
        }

