"""CLI application for trainer using Typer."""
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.prompt import Prompt, IntPrompt
from rich.table import Table

from ..utils.logger import Logger
from ..config import Config

app = typer.Typer(help="Trainer CLI - Train webpage classifier from extracted content")
console = Console()


def _completion_message(mode: int) -> str:
    """Return a mode-specific completion message."""
    if mode in (1, 2):
        return "[bold green]✓ Training completed![/bold green]"
    if mode == 3:
        return "[bold green]✓ Directory info displayed![/bold green]"
    if mode == 4:
        return "[bold green]✓ Configuration check completed![/bold green]"
    return "[bold green]✓ Operation completed![/bold green]"


def _build_trainer():
    """Import Trainer lazily so CLI help works even if ML deps are missing."""
    from ..core.trainer import Trainer
    return Trainer()


def _apply_models_dir(path: Path) -> bool:
    """Validate and set models directory path."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        Logger.error(f"Permission denied for models directory: {path}")
        return False
    except Exception as exc:
        Logger.error(f"Invalid models directory '{path}': {exc}")
        return False

    Config.MODELS_DIR = path
    return True


def _apply_output_dir(path: Path) -> bool:
    """Validate and set output directory path."""
    if not path.exists():
        Logger.error(f"Output directory does not exist: {path}")
        return False
    if not path.is_dir():
        Logger.error(f"Output path is not a directory: {path}")
        return False

    Config.OUTPUT_DIR = path
    return True


def show_directory_info():
    """Print available categories with extractor stats."""
    import json
    
    output_dir = Config.OUTPUT_DIR
    if not output_dir.exists():
        Logger.error(f"Output directory not found: {output_dir}")
        return
    
    table = Table(title="Available Categories", show_lines=True)
    table.add_column("Category", style="cyan", no_wrap=True)
    table.add_column("Extractor", style="green", justify="center")
    table.add_column("Success", style="green", justify="right")
    table.add_column("Failed", style="red", justify="right")
    
    for cat_dir in sorted(output_dir.iterdir()):
        if not cat_dir.is_dir():
            continue
        report = cat_dir / Config.EXTRACTOR_REPORT
        if not report.exists():
            table.add_row(cat_dir.name, "missing", "-", "-")
            continue
        try:
            data = json.loads(report.read_text(encoding='utf-8'))
            stats = data.get("stats", {})
            table.add_row(
                cat_dir.name,
                "✓",
                str(stats.get("success", 0)),
                str(stats.get("failed", 0)),
            )
        except Exception:
            table.add_row(cat_dir.name, "error", "-", "-")
    
    console.print(table)


def run_interactive():
    """Run interactive CLI loop for trainer."""
    console.print("\n[bold blue]═══ Trainer CLI ═══[/bold blue]\n")
    
    while True:
        console.print("[bold]Select mode:[/bold]")
        console.print("  1. Train on all categories")
        console.print("  2. Train on specific categories")
        console.print("  3. Show output directory info")
        console.print("  4. Configure directories")
        console.print("  5. Exit")
        
        mode = IntPrompt.ask("\nChoice", default=1)
        
        if mode == 5:
            console.print("\n[bold yellow]Goodbye![/bold yellow]\n")
            break

        operation_ok = True
        
        if mode == 1:
            trainer = _build_trainer()
            operation_ok = trainer.train_all() is not None
        
        elif mode == 2:
            categories = Prompt.ask("Enter category names (comma-separated)")
            cat_list = [c.strip() for c in categories.split(",") if c.strip()]
            if cat_list:
                trainer = _build_trainer()
                operation_ok = trainer.train_categories(cat_list) is not None
            else:
                Logger.warning("No categories entered.")
                operation_ok = False
        
        elif mode == 3:
            show_directory_info()
        
        elif mode == 4:
            console.print(f"\n[bold]Current configuration:[/bold]")
            console.print(f"  Output directory: {Config.OUTPUT_DIR}")
            console.print(f"  Models directory: {Config.MODELS_DIR}")
            
            change = Prompt.ask("\nChange output directory?", choices=["y", "n"], default="n")
            if change == "y":
                new_output = Prompt.ask("New output directory", default=str(Config.OUTPUT_DIR))
                candidate = Path(new_output)
                if _apply_output_dir(candidate):
                    console.print(f"[green]Updated output directory to: {Config.OUTPUT_DIR}[/green]")
            
            change = Prompt.ask("Change models directory?", choices=["y", "n"], default="n")
            if change == "y":
                new_models = Prompt.ask("New models directory", default=str(Config.MODELS_DIR))
                candidate = Path(new_models)
                if _apply_models_dir(candidate):
                    console.print(f"[green]Updated models directory to: {Config.MODELS_DIR}[/green]")
        
        else:
            Logger.error("Invalid mode selected")
            continue

        if operation_ok:
            console.print(f"\n{_completion_message(mode)}\n")
        else:
            console.print("\n[bold red]✗ Operation failed.[/bold red]\n")


@app.command()
def main(
    mode: Optional[int] = typer.Option(None, "--mode", "-m", help="1=all, 2=specific, 3=info, 4=config"),
    categories: Optional[str] = typer.Option(None, "--categories", "-c", help="Comma-separated category names for mode 2"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Override output directory path"),
    models_dir: Optional[Path] = typer.Option(None, "--models-dir", "-d", help="Override models output directory path")
):
    """Train webpage classifier from extracted content."""
    
    if output_dir:
        if not _apply_output_dir(output_dir):
            raise typer.Exit(1)
    if models_dir:
        if not _apply_models_dir(models_dir):
            raise typer.Exit(1)
    
    if mode is None:
        run_interactive()
        return
    
    console.print("\n[bold blue]═══ Trainer CLI ═══[/bold blue]\n")
    
    if mode == 1:
        trainer = _build_trainer()
        if trainer.train_all() is None:
            raise typer.Exit(1)
    
    elif mode == 2:
        if not categories:
            Logger.error("Category names required for mode 2")
            raise typer.Exit(1)
        cat_list = [c.strip() for c in categories.split(",") if c.strip()]
        trainer = _build_trainer()
        if trainer.train_categories(cat_list) is None:
            raise typer.Exit(1)
    
    elif mode == 3:
        show_directory_info()
    
    elif mode == 4:
        console.print(f"\n[bold]Current configuration:[/bold]")
        console.print(f"  Output directory: {Config.OUTPUT_DIR}")
        console.print(f"  Models directory: {Config.MODELS_DIR}")
        console.print("\nUse --output-dir and --models-dir flags to override")
    
    else:
        Logger.error("Invalid mode selected")
        raise typer.Exit(1)
    
    console.print(f"\n{_completion_message(mode)}\n")


def run():
    """Entry point for the CLI."""
    app()