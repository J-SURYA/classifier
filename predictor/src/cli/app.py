"""CLI application for the predictor using Typer."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

import typer
from rich.console import Console
from rich.prompt import Prompt, IntPrompt
from rich.table import Table

from ..config import Config
from ..utils.logger import Logger
from ..utils.async_runner import run_async

app = typer.Typer(help="Predictor CLI — classify webpages using a trained model")
console = Console()


def _build_predictor(model_version: str = Config.DEFAULT_MODEL_VERSION):
    from ..core.predictor import Predictor

    return Predictor(model_version)


def _make_batch_id(csv_path: Path) -> str:
    """Stable batch_id from CSV filename + content hash."""
    h = hashlib.md5(csv_path.name.encode()).hexdigest()[:6]
    return f"{csv_path.stem}_{h}"


def _is_valid_url(raw: str) -> bool:
    try:
        parsed = urlparse(raw.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def _normalise_url(raw: str) -> str:
    raw = raw.strip()
    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw
    return raw


def _preflight_csv(csv_path: Path, url_column: str) -> Optional[List[str]]:
    """Validate CSV and return list of valid URLs, or None to abort."""

    # 1. File readable
    if not csv_path.exists():
        Logger.error(f"CSV file not found: {csv_path}")
        return None

    # 2. Parse CSV
    try:
        with open(csv_path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            headers = reader.fieldnames or []
            rows = list(reader)
    except Exception as exc:
        Logger.error(f"Cannot parse CSV: {exc}")
        return None

    # 3. Column exists
    if url_column not in headers:
        Logger.error(
            f"Column '{url_column}' not found. "
            f"Available columns: {', '.join(headers)}"
        )
        return None

    # 4. Validate URLs
    valid_urls: List[str] = []
    invalid_rows: List[dict] = []

    for i, row in enumerate(rows, start=2):  # row 1 = header
        raw = (row.get(url_column) or "").strip()
        if not raw:
            invalid_rows.append({"row": i, "value": "(empty)", "reason": "Empty cell"})
            continue
        normalised = _normalise_url(raw)
        if not _is_valid_url(normalised):
            invalid_rows.append(
                {"row": i, "value": raw, "reason": "Invalid URL format"}
            )
            continue
        valid_urls.append(normalised)

    # 5. Preflight summary
    table = Table(title="CSV Preflight Summary", show_lines=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Count", style="white", justify="right")
    table.add_row("Total rows", str(len(rows)))
    table.add_row("Valid URLs", str(len(valid_urls)))
    table.add_row("Invalid/empty", str(len(invalid_rows)))
    console.print(table)

    if invalid_rows:
        console.print("\n[bold yellow]First 5 invalid rows:[/bold yellow]")
        inv_table = Table(show_lines=True)
        inv_table.add_column("Row", style="red", justify="right")
        inv_table.add_column("Value", style="yellow")
        inv_table.add_column("Reason", style="white")
        for r in invalid_rows[:5]:
            inv_table.add_row(str(r["row"]), r["value"], r["reason"])
        console.print(inv_table)

    # 6. Abort if no valid URLs
    if not valid_urls:
        Logger.error("No valid URLs found. Aborting.")
        return None

    # 7. User confirmation
    answer = Prompt.ask(
        f"\nProceed with [bold]{len(valid_urls)}[/bold] valid URLs?",
        choices=["y", "n"],
        default="n",
    )
    if answer.lower() != "y":
        console.print("[yellow]Aborted by user.[/yellow]")
        return None

    return valid_urls


def _display_results(results: List[dict]) -> None:
    """Render prediction stats as a Rich table."""
    table = Table(title="Prediction Results", show_lines=True)
    table.add_column("URL", style="cyan", no_wrap=False, max_width=50)
    table.add_column("Category", style="green", no_wrap=True)
    table.add_column("Confidence", style="white", justify="right")
    table.add_column("Margin", style="white", justify="right")
    table.add_column("Review", style="yellow", justify="center")
    table.add_column("Status", style="white", justify="center")

    for r in results:
        if r.get("status") != "success":
            table.add_row(
                r.get("source_url", "?"),
                "—",
                "—",
                "—",
                "—",
                f"[red]FAILED[/red]",
            )
            continue

        clf = r.get("classification", {})
        rev = r.get("review", {})
        top = clf.get("ranked_predictions", [{}])[0]
        assigned_category = clf.get("predicted_category") or top.get("category", "")

        review_str = (
            f"[red]YES[/red] {rev.get('review_reasons', [])}"
            if rev.get("requires_review")
            else "[green]no[/green]"
        )
        table.add_row(
            r.get("source_url", ""),
            assigned_category,
            f"{top.get('confidence_score', 0):.2%}",
            f"{clf.get('score_margin', 0):.2%}",
            review_str,
            "[green]✓[/green]",
        )

    console.print(table)

    success = sum(1 for r in results if r.get("status") == "success")
    flagged = sum(
        1 for r in results
        if r.get("status") == "success" and r.get("review", {}).get("requires_review")
    )
    console.print(
        f"\n[bold]Summary:[/bold] {success}/{len(results)} succeeded, "
        f"{flagged} flagged for review"
    )


def _show_history() -> None:
    """Display entries from index.jsonl as a Rich table."""
    index_path = Config.PREDICTION_DIR / Config.INDEX_FILE
    if not index_path.exists():
        Logger.warning("No prediction history found (index.jsonl missing).")
        return

    lines = index_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        Logger.warning("Prediction history is empty.")
        return

    table = Table(title="Prediction History", show_lines=True)
    table.add_column("Timestamp", style="cyan", no_wrap=True)
    table.add_column("URL", style="white", no_wrap=False, max_width=45)
    table.add_column("Mode", style="blue", justify="center")
    table.add_column("Status", style="white", justify="center")
    table.add_column("Model version", style="dim")

    # Show last 50 entries
    for line in lines[-50:]:
        try:
            entry = json.loads(line)
            status_str = (
                "[green]success[/green]"
                if entry.get("status") == "success"
                else "[red]failed[/red]"
            )
            table.add_row(
                entry.get("timestamp", "")[:19],
                entry.get("source_url", ""),
                entry.get("source_mode", ""),
                status_str,
                entry.get("model_version", ""),
            )
        except Exception:
            continue

    console.print(table)


def run_interactive() -> None:
    console.print("\n[bold blue]═══ Predictor CLI ═══[/bold blue]\n")

    while True:
        console.print("[bold]Select mode:[/bold]")
        console.print("  1. Classify single URL")
        console.print("  2. Classify from CSV")
        console.print("  3. Show prediction history")
        console.print("  4. Configure directories")
        console.print("  5. Exit")

        mode = IntPrompt.ask("\nChoice", default=1)

        if mode == 5:
            console.print("\n[bold yellow]Goodbye![/bold yellow]\n")
            break

        if mode == 1:
            url = Prompt.ask("Enter URL")
            url = _normalise_url(url)
            rank = IntPrompt.ask(
                "Classification rank", default=Config.DEFAULT_CLASSIFICATION_RANK
            )
            mv = Prompt.ask("Model version", default=Config.DEFAULT_MODEL_VERSION)
            try:
                predictor = _build_predictor(mv)
                results = run_async(predictor.predict_single(url, rank))
                _display_results(results)
            except Exception as exc:
                Logger.error(str(exc))

        elif mode == 2:
            csv_path_str = Prompt.ask("CSV file path")
            csv_path = Path(csv_path_str)
            url_column = Prompt.ask("URL column name")
            rank = IntPrompt.ask(
                "Classification rank", default=Config.DEFAULT_CLASSIFICATION_RANK
            )
            mv = Prompt.ask("Model version", default=Config.DEFAULT_MODEL_VERSION)

            valid_urls = _preflight_csv(csv_path, url_column)
            if valid_urls is None:
                continue

            batch_id = _make_batch_id(csv_path)
            try:
                predictor = _build_predictor(mv)
                results = run_async(predictor.predict_csv(valid_urls, batch_id, rank))
                _display_results(results)
            except Exception as exc:
                Logger.error(str(exc))

        elif mode == 3:
            _show_history()

        elif mode == 4:
            console.print(f"\n[bold]Current configuration:[/bold]")
            console.print(f"  Models directory:     {Config.MODELS_DIR}")
            console.print(f"  Prediction directory: {Config.PREDICTION_DIR}")

            if (Prompt.ask("Change models directory?", choices=["y", "n"], default="n") == "y"):
                p = Path(Prompt.ask("New models directory", default=str(Config.MODELS_DIR)))
                if p.exists():
                    Config.MODELS_DIR = p
                    console.print(f"[green]Updated: {Config.MODELS_DIR}[/green]")
                else:
                    Logger.error(f"Path does not exist: {p}")

            if (Prompt.ask("Change prediction directory?", choices=["y", "n"], default="n") == "y"):
                p = Path(Prompt.ask("New prediction directory", default=str(Config.PREDICTION_DIR)))
                p.mkdir(parents=True, exist_ok=True)
                Config.PREDICTION_DIR = p
                console.print(f"[green]Updated: {Config.PREDICTION_DIR}[/green]")

        else:
            Logger.error("Invalid mode selected")
            continue

        console.print()


@app.command()
def main(
    mode: Optional[int] = typer.Option(None, "--mode", "-m", help="1=single, 2=csv, 3=history, 4=config"),
    url: Optional[str] = typer.Option(None, "--url", "-u", help="URL for mode 1"),
    csv_file: Optional[Path] = typer.Option(None, "--csv", "-f", help="CSV file path for mode 2"),
    url_column: Optional[str] = typer.Option(None, "--url-column", "-c", help="URL column name for mode 2"),
    rank: int = typer.Option(Config.DEFAULT_CLASSIFICATION_RANK, "--rank", "-r", help="Number of top predictions to return"),
    model_version: str = typer.Option(Config.DEFAULT_MODEL_VERSION, "--model-version", "-v", help="Model version or 'latest'"),
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", "-d", help="Override models directory"),
    prediction_dir: Optional[Path] = typer.Option(None, "--prediction-dir", "-p", help="Override prediction output directory"),
):
    """Classify webpages using a trained model."""

    if models_dir:
        if not models_dir.exists():
            Logger.error(f"Models directory not found: {models_dir}")
            raise typer.Exit(1)
        Config.MODELS_DIR = models_dir

    if prediction_dir:
        prediction_dir.mkdir(parents=True, exist_ok=True)
        Config.PREDICTION_DIR = prediction_dir

    if mode is None:
        run_interactive()
        return

    console.print("\n[bold blue]═══ Predictor CLI ═══[/bold blue]\n")

    if mode == 1:
        if not url:
            Logger.error("--url required for mode 1")
            raise typer.Exit(1)
        target = _normalise_url(url)
        try:
            predictor = _build_predictor(model_version)
            results = run_async(predictor.predict_single(target, rank))
            _display_results(results)
        except Exception as exc:
            Logger.error(str(exc))
            raise typer.Exit(1)

    elif mode == 2:
        if not csv_file or not url_column:
            Logger.error("--csv and --url-column required for mode 2")
            raise typer.Exit(1)

        valid_urls = _preflight_csv(csv_file, url_column)
        if valid_urls is None:
            raise typer.Exit(1)

        batch_id = _make_batch_id(csv_file)
        try:
            predictor = _build_predictor(model_version)
            results = run_async(predictor.predict_csv(valid_urls, batch_id, rank))
            _display_results(results)
        except Exception as exc:
            Logger.error(str(exc))
            raise typer.Exit(1)

    elif mode == 3:
        _show_history()

    elif mode == 4:
        console.print(f"  Models directory:     {Config.MODELS_DIR}")
        console.print(f"  Prediction directory: {Config.PREDICTION_DIR}")
        console.print("\nUse --models-dir and --prediction-dir to override.")

    else:
        Logger.error("Invalid mode selected")
        raise typer.Exit(1)

    console.print()


def run():
    app()
