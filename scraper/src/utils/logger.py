"""Logging utilities for the scraper system."""
import logging
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel

from ..config import Config

console = Console()


class Logger:
    """Simple logging utility."""
    
    _initialized = False
    
    @classmethod
    def _setup(cls):
        """Setup logging configuration."""
        if cls._initialized:
            return
        
        # Create log directory if needed
        Config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=getattr(logging, Config.LOG_LEVEL),
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(Config.LOG_FILE, encoding='utf-8')
            ]
        )
        cls._initialized = True
    
    @classmethod
    def info(cls, message: str):
        cls._setup()
        logging.info(message)
        console.print(f"[cyan]  ℹ  {message}[/cyan]")
    
    @classmethod
    def error(cls, message: str):
        cls._setup()
        logging.error(message)
        console.print(f"[red]  ✗  {message}[/red]")
    
    @classmethod
    def warning(cls, message: str):
        cls._setup()
        logging.warning(message)
        console.print(f"[yellow]  ⚠  {message}[/yellow]")
    
    @classmethod
    def debug(cls, message: str):
        cls._setup()
        logging.debug(message)
        console.print(f"[dim]  ▸  {message}[/dim]")
    
    @classmethod
    def success(cls, message: str):
        cls._setup()
        logging.info(message)
        console.print(f"[green]  ✓  {message}[/green]")
    
    @classmethod
    def section(cls, title: str):
        console.print(Panel(f"[bold]{title}[/bold]", expand=False))
    
    @classmethod
    def sheet_start(cls, sheet_name: str):
        cls.info(f"{'='*60}")
        cls.info(f"Processing sheet: {sheet_name}")
        cls.info(f"{'='*60}")
    
    @classmethod
    def sheet_end(cls, sheet_name: str, success: int, failed: int):
        cls.info(f"Sheet '{sheet_name}' complete: {success} succeeded, {failed} failed")
    
    @classmethod
    def url_result(cls, url: str, status: str, paths: Optional[dict] = None, error: Optional[str] = None):
        if status == "success" and paths:
            cls.success(url)
            cls.debug(f"    → {paths.get('rendered', 'N/A')}")
            cls.debug(f"    → {paths.get('parsed', 'N/A')}")
        else:
            cls.error(f"{url}: {error or 'Unknown error'}")
    
    @classmethod
    def progress(cls, category: str, current: int, total: int):
        cls.info(f"  Progress: {current}/{total} URLs processed")