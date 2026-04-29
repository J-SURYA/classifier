"""CLI application for the predictor using Typer."""

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import pandas as pd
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
    """Timestamped CSV batch_id so each run gets a new output folder."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"csv_{ts}"


def _make_labelled_batch_id(workbook_path: Path) -> str:
    """Timestamped batch_id so each labelled run gets a new output folder."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"labelled_{ts}"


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


def _normalise_name(name: str) -> str:
    """Normalise labels/sheet names for lenient matching."""
    return re.sub(r"[^a-z0-9]+", "", (name or "").strip().lower())


def _find_url_column(df: pd.DataFrame, preferred: str = "URL") -> Optional[str]:
    """Find URL column with case-insensitive fallback."""
    if preferred in df.columns:
        return preferred

    preferred_norm = preferred.strip().lower()
    for col in df.columns:
        if str(col).strip().lower() == preferred_norm:
            return col

    for col in df.columns:
        if str(col).strip().lower() == "url":
            return col
    return None


def _extract_labelled_cases(
    workbook_path: Path,
    model_categories: List[str],
    url_column: str = "URL",
) -> Optional[dict]:
    """Return labelled URL cases from workbook sheets matching trained categories."""
    if not workbook_path.exists():
        Logger.error(f"Workbook not found: {workbook_path}")
        return None

    try:
        excel = pd.ExcelFile(workbook_path)
    except Exception as exc:
        Logger.error(f"Cannot open workbook: {exc}")
        return None

    category_lookup: Dict[str, str] = {
        _normalise_name(cat): cat for cat in model_categories
    }

    matched_sheets: List[dict] = []
    ignored_sheets: List[str] = []
    cases: List[dict] = []
    invalid_rows: List[dict] = []
    rows_scanned = 0

    for sheet_name in excel.sheet_names:
        norm = _normalise_name(sheet_name)
        expected_category = category_lookup.get(norm)
        if not expected_category:
            ignored_sheets.append(sheet_name)
            continue

        try:
            df = pd.read_excel(excel, sheet_name=sheet_name)
        except Exception as exc:
            Logger.warning(f"Cannot parse sheet '{sheet_name}': {exc}")
            ignored_sheets.append(sheet_name)
            continue

        col = _find_url_column(df, url_column)
        if not col:
            Logger.warning(
                f"Skipping sheet '{sheet_name}' (missing URL column '{url_column}')"
            )
            ignored_sheets.append(sheet_name)
            continue

        valid_for_sheet = 0
        for idx, val in enumerate(df[col].tolist(), start=2):
            rows_scanned += 1
            raw = str(val).strip() if val is not None else ""
            if not raw or raw.lower() == "nan":
                invalid_rows.append(
                    {
                        "sheet": sheet_name,
                        "row": idx,
                        "value": "(empty)",
                        "reason": "Empty cell",
                    }
                )
                continue

            normalised = _normalise_url(raw)
            if not _is_valid_url(normalised):
                invalid_rows.append(
                    {
                        "sheet": sheet_name,
                        "row": idx,
                        "value": raw,
                        "reason": "Invalid URL format",
                    }
                )
                continue

            cases.append(
                {
                    "url": normalised,
                    "expected_category": expected_category,
                    "sheet_name": sheet_name,
                    "row_number": idx,
                }
            )
            valid_for_sheet += 1

        matched_sheets.append(
            {
                "sheet_name": sheet_name,
                "expected_category": expected_category,
                "rows_scanned": len(df),
                "valid_urls": valid_for_sheet,
            }
        )

    found_category_norms = {_normalise_name(s["expected_category"]) for s in matched_sheets}
    missing_categories = [
        cat for cat in model_categories if _normalise_name(cat) not in found_category_norms
    ]

    table = Table(title="Labelled Workbook Preflight", show_lines=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Count", style="white", justify="right")
    table.add_row("Workbook sheets", str(len(excel.sheet_names)))
    table.add_row("Matched category sheets", str(len(matched_sheets)))
    table.add_row("Rows scanned", str(rows_scanned))
    table.add_row("Valid URLs", str(len(cases)))
    table.add_row("Invalid/empty", str(len(invalid_rows)))
    table.add_row("Missing model categories", str(len(missing_categories)))
    console.print(table)

    if ignored_sheets:
        console.print(
            "[yellow]Ignored sheets (no matching model category or invalid format): "
            + ", ".join(ignored_sheets[:10])
            + (" ..." if len(ignored_sheets) > 10 else "")
            + "[/yellow]"
        )

    if missing_categories:
        console.print(
            "[yellow]Model categories missing in workbook: "
            + ", ".join(missing_categories[:10])
            + (" ..." if len(missing_categories) > 10 else "")
            + "[/yellow]"
        )

    if invalid_rows:
        console.print("\n[bold yellow]First 5 invalid rows:[/bold yellow]")
        inv_table = Table(show_lines=True)
        inv_table.add_column("Sheet", style="red")
        inv_table.add_column("Row", style="red", justify="right")
        inv_table.add_column("Value", style="yellow")
        inv_table.add_column("Reason", style="white")
        for r in invalid_rows[:5]:
            inv_table.add_row(r["sheet"], str(r["row"]), r["value"], r["reason"])
        console.print(inv_table)

    if not cases:
        Logger.error("No valid labelled URLs found. Aborting.")
        return None

    answer = Prompt.ask(
        f"\nProceed with [bold]{len(cases)}[/bold] labelled URLs?",
        choices=["y", "n"],
        default="n",
    )
    if answer.lower() != "y":
        console.print("[yellow]Aborted by user.[/yellow]")
        return None

    return {
        "cases": cases,
        "matched_sheets": matched_sheets,
        "ignored_sheets": ignored_sheets,
        "missing_categories": missing_categories,
        "rows_scanned": rows_scanned,
    }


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


def _build_labelled_results_payload(
    workbook_path: Path,
    model_version: str,
    batch_id: str,
    cases: List[dict],
    predictions: List[dict],
    matched_sheets: List[dict],
    ignored_sheets: List[str],
    missing_categories: List[str],
    url_column: str,
) -> dict:
    """Build dedicated results.json format for labelled workbook prediction."""
    total = len(cases)
    succeeded = 0
    failed = 0
    correct = 0
    flagged = 0

    per_category: Dict[str, dict] = {}
    rows: List[dict] = []

    for case, pred in zip(cases, predictions):
        expected = case["expected_category"]
        bucket = per_category.setdefault(
            expected,
            {
                "category": expected,
                "samples": 0,
                "succeeded": 0,
                "failed": 0,
                "correct": 0,
                "incorrect": 0,
                "accuracy": 0.0,
            },
        )
        bucket["samples"] += 1

        if pred.get("status") != "success":
            failed += 1
            bucket["failed"] += 1
            row = {
                "url": case["url"],
                "sheet_name": case["sheet_name"],
                "row_number": case["row_number"],
                "expected_category": expected,
                "status": "failed",
                "predicted_category": "",
                "final_category": "",
                "is_correct": False,
                "error": pred.get("error", "unknown"),
                "url_id": pred.get("url_id", ""),
            }
            rows.append(row)
            continue

        succeeded += 1
        bucket["succeeded"] += 1

        clf = pred.get("classification", {})
        rev = pred.get("review", {})
        ranked = clf.get("ranked_predictions", [{}])
        top = ranked[0] if ranked else {}
        raw_ranked = clf.get("raw_ranked_predictions", [{}])
        raw_top = raw_ranked[0] if raw_ranked else {}

        predicted = clf.get("raw_predicted_category") or raw_top.get("category", "")
        final_category = clf.get("predicted_category") or top.get("category", "")
        is_correct = final_category == expected

        if is_correct:
            correct += 1
            bucket["correct"] += 1
        else:
            bucket["incorrect"] += 1

        if rev.get("requires_review"):
            flagged += 1

        rows.append(
            {
                "url": case["url"],
                "sheet_name": case["sheet_name"],
                "row_number": case["row_number"],
                "expected_category": expected,
                "status": "success",
                "predicted_category": predicted,
                "final_category": final_category,
                "is_correct": is_correct,
                "confidence_score": top.get("confidence_score", 0.0),
                "score_margin": clf.get("score_margin", 0.0),
                "requires_review": rev.get("requires_review", False),
                "review_reasons": rev.get("review_reasons", []),
                "rejected_to_unknown": clf.get("rejected_to_unknown", False),
                "error": "",
                "url_id": pred.get("url_id", ""),
            }
        )

    for bucket in per_category.values():
        bucket["accuracy"] = round(
            (bucket["correct"] / bucket["samples"]) if bucket["samples"] else 0.0,
            6,
        )

    incorrect = total - correct
    overall_accuracy = (correct / total) if total else 0.0
    evaluated_accuracy = (correct / succeeded) if succeeded else 0.0

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_mode": "labelled",
        "test_type": "single_workbook_overall",
        "batch_id": batch_id,
        "input": {
            "workbook_path": str(workbook_path),
            "url_column": url_column,
            "matched_sheets": matched_sheets,
            "ignored_sheets": ignored_sheets,
            "missing_model_categories": missing_categories,
        },
        "model": {
            "model_version": model_version,
        },
        "stats": {
            "total_samples": total,
            "succeeded": succeeded,
            "failed": failed,
            "correct": correct,
            "incorrect": incorrect,
            "flagged_review": flagged,
            "overall_accuracy": round(overall_accuracy, 6),
            "evaluated_accuracy": round(evaluated_accuracy, 6),
        },
        "per_category": sorted(
            per_category.values(), key=lambda x: x["category"].lower()
        ),
        "results": rows,
    }


def _display_labelled_summary(payload: dict) -> None:
    """Render labelled test accuracy summary."""
    stats = payload.get("stats", {})
    console.print("\n[bold green]Labelled Evaluation Summary[/bold green]")
    console.print(
        f"Total: {stats.get('total_samples', 0)}, "
        f"Correct: {stats.get('correct', 0)}, "
        f"Failed: {stats.get('failed', 0)}, "
        f"Overall accuracy: {stats.get('overall_accuracy', 0):.2%}"
    )

    table = Table(title="Per-Category Accuracy", show_lines=True)
    table.add_column("Category", style="cyan")
    table.add_column("Samples", style="white", justify="right")
    table.add_column("Correct", style="green", justify="right")
    table.add_column("Failed", style="red", justify="right")
    table.add_column("Accuracy", style="white", justify="right")

    for row in payload.get("per_category", []):
        table.add_row(
            row.get("category", ""),
            str(row.get("samples", 0)),
            str(row.get("correct", 0)),
            str(row.get("failed", 0)),
            f"{row.get('accuracy', 0.0):.2%}",
        )
    console.print(table)


def run_interactive() -> None:
    console.print("\n[bold blue]═══ Predictor CLI ═══[/bold blue]\n")

    while True:
        console.print("[bold]Select mode:[/bold]")
        console.print("  1. Classify single URL")
        console.print("  2. Classify from CSV")
        console.print("  3. Show prediction history")
        console.print("  4. Configure directories")
        console.print("  5. Classify labelled workbook")
        console.print("  6. Exit")

        mode = IntPrompt.ask("\nChoice", default=1)

        if mode == 6:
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

        elif mode == 5:
            workbook = Path(Prompt.ask("Labelled workbook path (.xlsx)", default=str(Config.LABELLED_DATA_DIR)))
            url_col = Prompt.ask("URL column name", default="URL")
            rank = IntPrompt.ask(
                "Classification rank", default=Config.DEFAULT_CLASSIFICATION_RANK
            )
            mv = Prompt.ask("Model version", default=Config.DEFAULT_MODEL_VERSION)

            try:
                predictor = _build_predictor(mv)
                extracted = _extract_labelled_cases(
                    workbook,
                    predictor.model_loader.categories,
                    url_column=url_col,
                )
                if extracted is None:
                    continue

                cases = extracted["cases"]
                urls = [c["url"] for c in cases]
                batch_id = _make_labelled_batch_id(workbook)

                predictions = run_async(
                    predictor.predict_labelled(urls, batch_id, rank)
                )

                payload = _build_labelled_results_payload(
                    workbook_path=workbook,
                    model_version=predictor.model_loader.version,
                    batch_id=batch_id,
                    cases=cases,
                    predictions=predictions,
                    matched_sheets=extracted["matched_sheets"],
                    ignored_sheets=extracted["ignored_sheets"],
                    missing_categories=extracted["missing_categories"],
                    url_column=url_col,
                )

                out_root = Config.PREDICTION_DIR / batch_id
                out_root.mkdir(parents=True, exist_ok=True)
                out_path = out_root / "results.json"
                out_path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                Logger.success(f"Labelled results saved → {out_path}")
                _display_labelled_summary(payload)

            except Exception as exc:
                Logger.error(str(exc))

        else:
            Logger.error("Invalid mode selected")
            continue

        console.print()


@app.command()
def main(
    mode: Optional[int] = typer.Option(None, "--mode", "-m", help="1=single, 2=csv, 3=history, 4=config, 5=labelled"),
    url: Optional[str] = typer.Option(None, "--url", "-u", help="URL for mode 1"),
    csv_file: Optional[Path] = typer.Option(None, "--csv", "-f", help="CSV file path for mode 2"),
    url_column: Optional[str] = typer.Option(None, "--url-column", "-c", help="URL column name for mode 2"),
    labelled_file: Optional[Path] = typer.Option(Config.LABELLED_DATA_DIR, "--labelled-file", "-l", help="Labelled workbook path (.xlsx) for mode 5"),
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

    elif mode == 5:
        if not labelled_file:
            Logger.error("--labelled-file required for mode 5")
            raise typer.Exit(1)

        url_col = url_column or "URL"
        try:
            predictor = _build_predictor(model_version)
            extracted = _extract_labelled_cases(
                labelled_file,
                predictor.model_loader.categories,
                url_column=url_col,
            )
            if extracted is None:
                raise typer.Exit(1)

            cases = extracted["cases"]
            urls = [c["url"] for c in cases]
            batch_id = _make_labelled_batch_id(labelled_file)

            predictions = run_async(predictor.predict_labelled(urls, batch_id, rank))

            payload = _build_labelled_results_payload(
                workbook_path=labelled_file,
                model_version=predictor.model_loader.version,
                batch_id=batch_id,
                cases=cases,
                predictions=predictions,
                matched_sheets=extracted["matched_sheets"],
                ignored_sheets=extracted["ignored_sheets"],
                missing_categories=extracted["missing_categories"],
                url_column=url_col,
            )

            out_root = Config.PREDICTION_DIR / batch_id
            out_root.mkdir(parents=True, exist_ok=True)
            out_path = out_root / "results.json"
            out_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            Logger.success(f"Labelled results saved → {out_path}")
            _display_labelled_summary(payload)

        except typer.Exit:
            raise
        except Exception as exc:
            Logger.error(str(exc))
            raise typer.Exit(1)

    else:
        Logger.error("Invalid mode selected")
        raise typer.Exit(1)

    console.print()


def run():
    app()
