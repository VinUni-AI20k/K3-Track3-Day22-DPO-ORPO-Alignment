from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich import print as rprint
from rich.console import Console
from rich.table import Table

from .config import load_config
from .data import load_jsonl, split_by_prompt
from .evaluate import evaluate_dataset, write_metrics
from .trainers import PreferenceTrainer, TrainingConfig

app = typer.Typer(help="Preference alignment lab CLI")
console = Console()


@app.command()
def validate(data: Path) -> None:
    """Validate and inspect a preference dataset in JSONL format."""
    try:
        examples = load_jsonl(data, strict=True)
        rprint(f"[bold green][OK] Successfully validated {len(examples)} preference examples from {data}[/bold green]")
    except Exception as exc:
        rprint(f"[bold red][FAIL] Validation failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def train(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML configuration file"),
    ] = Path("configs/local.yaml"),
) -> None:
    """Run preference alignment training (DPO / ORPO / Mock)."""
    cfg = load_config(config)
    train_path = cfg["paths"]["train_data"]
    output_dir = cfg["paths"].get("output_dir", "outputs")

    examples = load_jsonl(train_path)
    train_ex, val_ex = split_by_prompt(examples, validation_ratio=0.2, seed=cfg.get("seed", 42))

    train_cfg = TrainingConfig(
        method=cfg.get("training", {}).get("method", "dpo"),
        beta=float(cfg.get("training", {}).get("beta", 0.1)),
        lambda_orpo=float(cfg.get("training", {}).get("lambda_orpo", 0.1)),
        max_length=int(cfg.get("training", {}).get("max_length", 512)),
        batch_size=int(cfg.get("training", {}).get("batch_size", 2)),
        output_dir=output_dir,
    )

    rprint(f"[bold blue]Starting {train_cfg.method.upper()} Alignment Training...[/bold blue]")
    trainer = PreferenceTrainer(train_cfg)
    results = trainer.train(train_ex, val_ex)

    table = Table(title="Training Epoch Summary")
    table.add_column("Epoch", justify="center", style="cyan")
    table.add_column("Loss", justify="right", style="green")
    for item in results["history"]:
        table.add_row(str(int(item["epoch"])), f"{item['loss']:.4f}")
    console.print(table)

    rprint(f"[bold green][OK] Training complete. Metrics saved to {output_dir}/metrics.json[/bold green]")


@app.command()
def evaluate(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML configuration file"),
    ] = Path("configs/local.yaml"),
) -> None:
    """Evaluate preference pairs and compute alignment metrics."""
    cfg = load_config(config)
    data_path = cfg["paths"]["train_data"]
    output_dir = cfg["paths"].get("output_dir", "outputs")

    examples = load_jsonl(data_path)
    metrics = evaluate_dataset(examples)

    out_file = write_metrics(metrics, output_dir)

    table = Table(title="Preference Evaluation Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")

    for key, val in metrics.items():
        table.add_row(key.replace("_", " ").title(), f"{val}")

    console.print(table)
    rprint(f"[bold green][OK] Wrote evaluation metrics to {out_file}[/bold green]")



if __name__ == "__main__":
    app()

