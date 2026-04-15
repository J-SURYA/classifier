"""CLI application for extraction using Typer."""
import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.prompt import Prompt, IntPrompt
from rich.table import Table

from ..core.extractor import Extractor
from ..utils.logger import Logger
from ..config import Config

app = typer.Typer(help="Documentation Extractor CLI - Extract structured content from parsed HTML files")
console = Console()


def _completion_message(mode: int) -> str:
    """Return a mode-specific completion message."""
    if mode == 1:
        return "[bold green]✓ All categories extraction completed![/bold green]"
    if mode == 2:
        return "[bold green]✓ Category extraction completed![/bold green]"
    if mode == 3:
        return "[bold green]✓ Single file extraction completed![/bold green]"
    if mode == 4:
        return "[bold green]✓ Configuration check completed![/bold green]"
    return "[bold green]✓ Operation completed![/bold green]"


def get_scraped_directory() -> Path:
    """Get category directory or prompt user."""
    if Config.OUTPUT_DIR.exists():
        categories = [
            d for d in Config.OUTPUT_DIR.iterdir()
            if d.is_dir() and any(p.is_file() for p in d.glob(f"*/{Config.PARSED_FILE}"))
        ]
        
        if categories:
            console.print("\n[bold]Found categories with parsed files:[/bold]")
            for i, cat in enumerate(categories, 1):
                parsed_count = len(list(cat.glob(f"*/{Config.PARSED_FILE}")))
                console.print(f"  {i}. {cat.name} ({parsed_count} files)")
            
            console.print(f"  {len(categories) + 1}. Use custom directory")
            
            choice = IntPrompt.ask("\nSelect directory", default=1)
            if choice <= len(categories):
                return categories[choice - 1]
    
    custom_path = Prompt.ask("Enter category directory path", default=str(Config.OUTPUT_DIR))
    return Path(custom_path)


def run_extract_all_mode():
    """Handle extraction of all categories (synchronous)."""
    console.print(f"\n[bold]Extracting all categories from: {Config.OUTPUT_DIR}[/bold]\n")
    
    extractor = Extractor()
    results = extractor.extract_all_categories_sync()
    
    # Display summary
    if results:
        table = Table(title="Extraction Summary")
        table.add_column("Category", style="cyan")
        table.add_column("Files", justify="right")
        table.add_column("Successful", justify="right", style="green")
        table.add_column("Failed", justify="right", style="red")
        table.add_column("Output", style="blue")
        
        for category, files in results.items():
            success = sum(1 for f in files if f["status"] == "success")
            failed = len(files) - success
            output_path = Config.OUTPUT_DIR / category
            table.add_row(category, str(len(files)), str(success), str(failed), str(output_path))
        
        console.print(table)


def run_extract_category_mode(category: str):
    """Handle extraction of a specific category (synchronous)."""
    category_dir = Config.OUTPUT_DIR / category
    
    if not category_dir.exists():
        Logger.error(f"Category '{category}' not found in {Config.OUTPUT_DIR}")
        return
    
    parsed_files = list(category_dir.glob(f"*/{Config.PARSED_FILE}"))
    
    if not parsed_files:
        Logger.warning(f"No parsed files found in category '{category}'")
        return
    
    console.print(f"\n[bold]Extracting category: {category}[/bold]")
    console.print(f"Found {len(parsed_files)} parsed files\n")
    
    extractor = Extractor()
    results = extractor.extract_category_sync(category)
    
    # Display results
    if results:
        success_count = sum(1 for r in results if r["status"] == "success")
        failed_count = len(results) - success_count
        
        table = Table(title=f"Extraction Results - {category}")
        table.add_column("File ID", style="cyan")
        table.add_column("Status", style="green" if success_count > 0 else "red")
        table.add_column("Words", justify="right")
        table.add_column("Blocks", justify="right")
        table.add_column("Output", style="blue")
        
        for result in results:
            if result["status"] == "success":
                stats = result.get("statistics", {})
                output_path = Config.OUTPUT_DIR / category / result['file_id'] / "data.json"
                table.add_row(
                    result["file_id"],
                    "✓ SUCCESS",
                    str(stats.get("total_words", 0)),
                    str(stats.get("total_blocks", 0)),
                    str(output_path)
                )
            else:
                table.add_row(
                    result["file_id"],
                    "✗ FAILED",
                    "-",
                    "-",
                    "-",
                    style="red"
                )
        
        console.print(table)
        console.print(f"\n[bold]Summary:[/bold] {success_count} succeeded, {failed_count} failed")
        console.print(f"Output directory: {Config.OUTPUT_DIR / category}")


def run_extract_single_mode(entry_path: Path):
    """Handle extraction of a single URL folder or parsed file (synchronous)."""
    if not entry_path.exists():
        Logger.error(f"Path not found: {entry_path}")
        return

    file_path = entry_path / Config.PARSED_FILE if entry_path.is_dir() else entry_path
    
    if file_path.name != Config.PARSED_FILE:
        Logger.warning(f"File doesn't follow parsed.html naming convention: {file_path}")
        confirm = Prompt.ask("Continue anyway?", choices=["y", "n"], default="n")
        if confirm == "n":
            return
    
    console.print(f"\n[bold]Extracting: {file_path.name}[/bold]")
    
    extractor = Extractor()
    result = extractor.extract_single_file(str(file_path))
    
    if result["status"] == "success":
        console.print(f"\n[bold green]✓ Extraction successful![/bold green]")
        console.print(f"  JSON: {result['output_paths']['json']}")
        console.print(f"  TXT:  {result['output_paths']['txt']}")
        
        stats = result["statistics"]
        console.print(f"\n[bold]Statistics:[/bold]")
        console.print(f"  Total blocks: {stats['total_blocks']}")
        console.print(f"  Total words:  {stats['total_words']}")
        console.print(f"  Total chars:  {stats['total_chars']}")
    else:
        console.print(f"\n[bold red]✗ Extraction failed: {result['error']}[/bold red]")


def run_interactive_loop():
    """Run interactive CLI loop for extraction."""
    console.print("\n[bold blue]═══ Documentation Extractor CLI ═══[/bold blue]\n")
    
    while True:
        console.print("[bold]Select mode:[/bold]")
        console.print("  1. Extract all categories")
        console.print("  2. Extract a specific category")
        console.print("  3. Extract a single file")
        console.print("  4. Configure output directory")
        console.print("  5. Exit")
        
        mode = IntPrompt.ask("\nChoice", default=1)
        
        if mode == 5:
            console.print("\n[bold yellow]Goodbye![/bold yellow]\n")
            break
        
        if mode == 1:
            run_extract_all_mode()
        
        elif mode == 2:
            # Show available categories
            if Config.OUTPUT_DIR.exists():
                categories = [
                    d for d in Config.OUTPUT_DIR.iterdir()
                    if d.is_dir() and any(p.is_file() for p in d.glob(f"*/{Config.PARSED_FILE}"))
                ]
                if categories:
                    console.print("\n[bold]Available categories:[/bold]")
                    for i, cat in enumerate(categories, 1):
                        parsed_count = len(list(cat.glob(f"*/{Config.PARSED_FILE}")))
                        console.print(f"  {i}. {cat.name} ({parsed_count} files)")
                    
                    choice = IntPrompt.ask("\nSelect category", default=1)
                    if 1 <= choice <= len(categories):
                        selected_category = categories[choice - 1].name
                        run_extract_category_mode(selected_category)
                    else:
                        Logger.error("Invalid category selection")
                else:
                    Logger.warning(f"No categories found in {Config.OUTPUT_DIR}")
            else:
                Logger.error(f"Output directory not found: {Config.OUTPUT_DIR}")
        
        elif mode == 3:
            entry_path = Prompt.ask("Enter path to URL folder or parsed HTML file")
            run_extract_single_mode(Path(entry_path))
        
        elif mode == 4:
            console.print(f"\n[bold]Current configuration:[/bold]")
            console.print(f"  Output directory: {Config.OUTPUT_DIR}")
            
            change = Prompt.ask("\nChange output directory?", choices=["y", "n"], default="n")
            if change == "y":
                new_output = Prompt.ask("New output directory", default=str(Config.OUTPUT_DIR))
                Config.OUTPUT_DIR = Path(new_output)
                console.print(f"[green]Updated output directory to: {Config.OUTPUT_DIR}[/green]")
        
        else:
            Logger.error("Invalid mode selected")
            continue
        
        console.print(f"\n{_completion_message(mode)}\n")


@app.command()
def main(
    mode: Optional[int] = typer.Option(None, "--mode", "-m", help="Mode: 1=all, 2=category, 3=single, 4=config, 5=exit"),
    category: Optional[str] = typer.Option(None, "--category", "-c", help="Category name for mode 2"),
    entry: Optional[Path] = typer.Option(
        None,
        "--entry",
        "--file",
        "--url-folder",
        "-u",
        "-f",
        help="URL folder path or parsed.html path for mode 3"
    ),
    scraped_dir: Optional[Path] = typer.Option(None, "--scraped-dir", "-o", help="Output root directory for category/url data")
):
    """Documentation Extractor - Extract structured content from parsed HTML files."""
    
    # Update configuration if provided
    if scraped_dir:
        Config.OUTPUT_DIR = scraped_dir
    
    # Interactive loop if no arguments provided
    if mode is None:
        run_interactive_loop()
        return
    
    console.print("\n[bold blue]═══ Documentation Extractor CLI ═══[/bold blue]\n")
    
    if mode == 1:
        run_extract_all_mode()
    
    elif mode == 2:
        if category:
            run_extract_category_mode(category)
        else:
            Logger.error("Category name required for mode 2")
            raise typer.Exit(1)
    
    elif mode == 3:
        if entry:
            run_extract_single_mode(entry)
        else:
            Logger.error("URL folder or file path required for mode 3")
            raise typer.Exit(1)
    
    elif mode == 4:
        console.print(f"\n[bold]Current configuration:[/bold]")
        console.print(f"  Output directory: {Config.OUTPUT_DIR}")
        
        change = Prompt.ask("\nChange scraped directory?", choices=["y", "n"], default="n")
        if change == "y":
            new_output = Prompt.ask("New output directory", default=str(Config.OUTPUT_DIR))
            Config.OUTPUT_DIR = Path(new_output)
            console.print(f"[green]Updated output directory to: {Config.OUTPUT_DIR}[/green]")
    
    elif mode == 5:
        console.print("\n[bold yellow]Goodbye![/bold yellow]\n")
        return
    
    else:
        Logger.error("Invalid mode selected")
        raise typer.Exit(1)
    
    console.print(f"\n{_completion_message(mode)}\n")


def run():
    """Entry point for the CLI."""
    app()