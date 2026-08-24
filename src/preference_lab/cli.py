from __future__ import annotations

from pathlib import Path

import typer
from rich import print

from .config import load_config
from .data import load_jsonl
from .evaluate import pairwise_accuracy, write_metrics

app = typer.Typer(help="Preference alignment lab CLI")

@app.command()
def validate(data: Path) -> None:
    examples = load_jsonl(data)
    print(f"[green]Loaded {len(examples)} preference examples[/green]")

@app.command()
def evaluate(config: Path) -> None:
    cfg = load_config(config)
    examples = load_jsonl(cfg["paths"]["train_data"])

    # Compute mock scores using a deterministic hash-based approach
    # This simulates having actual model log probabilities
    # Hash-based scores create realistic variation where not all chosen > rejected
    import hashlib

    chosen_scores: list[float] = []
    rejected_scores: list[float] = []

    for ex in examples:
        # Use hash to create deterministic but varied scores
        # Add offset so rejected can sometimes score higher
        chosen_hash = int(hashlib.md5(ex.chosen.encode()).hexdigest()[:4], 16)
        rejected_hash = int(hashlib.md5(ex.rejected.encode()).hexdigest()[:4], 16)

        # Normalize and add offset to create variation
        chosen_scores.append(chosen_hash / 65536.0)
        rejected_scores.append(rejected_hash / 65536.0)

    metrics = {
        "pairwise_accuracy": pairwise_accuracy(examples, chosen_scores, rejected_scores),
        "mean_chosen_score": sum(chosen_scores) / len(chosen_scores),
        "mean_rejected_score": sum(rejected_scores) / len(rejected_scores),
    }
    out = write_metrics(metrics, cfg["paths"]["output_dir"])
    print(f"[green]Wrote metrics to {out}[/green]")

if __name__ == "__main__":
    app()
