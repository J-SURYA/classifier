"""Logging utilities for the scraper."""
import sys
from datetime import datetime
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

console = Console()


class Logger:
    """Handles all logging output for the scraper."""
    
    @staticmethod
    def info(message: str):
        console.print(f"[blue]INFO:[/blue] {message}")
    
    @staticmethod
    def success(message: str):
        console.print(f"[green]✓[/green] {message}")
    
    @staticmethod
    def error(message: str):
        console.print(f"[red]ERROR:[/red] {message}")
    
    @staticmethod
    def warning(message: str):
        console.print(f"[yellow]WARNING:[/yellow] {message}")
    
    @staticmethod
    def progress(category: str, current: int, total: int):
        console.print(f"Processing category: [cyan]{category}[/cyan] ({current}/{total} completed)")
    
    @staticmethod
    def sheet_start(sheet_name: str):
        console.print(f"\n[bold]Started processing:[/bold] [cyan]{sheet_name}[/cyan]")
    
    @staticmethod
    def sheet_end(sheet_name: str, success: int, failed: int):
        console.print(
            f"[bold]Completed:[/bold] [cyan]{sheet_name}[/cyan] | "
            f"[green]Success: {success}[/green] | [red]Failed: {failed}[/red]"
        )
    
    @staticmethod
    def url_result(url: str, status: str, paths: Optional[dict] = None, error: Optional[str] = None):
        if status == "success" and paths:
            console.print(f"  [green]✓[/green] {url}")
            console.print(f"    → {paths.get('rendered', 'N/A')}")
            console.print(f"    → {paths.get('parsed', 'N/A')}")
        else:
            console.print(f"  [red]✗[/red] {url} | Reason: {error or 'Unknown error'}")

    @staticmethod
    def create_progress():
        return Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console
        )
