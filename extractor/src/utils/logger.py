"""Logging utilities for the extraction system."""
import logging
from pathlib import Path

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
        
        Config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        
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
    def category_start(cls, category: str):
        cls.info(f"{'='*60}")
        cls.info(f"Processing category: {category}")
        cls.info(f"{'='*60}")
    
    @classmethod
    def category_end(cls, category: str, success: int, failed: int):
        cls.info(f"Category '{category}' complete: {success} succeeded, {failed} failed")
    
    @classmethod
    def file_result(cls, filename: str, status: str, output_path: str = None, error: str = None):
        if status == "success":
            cls.success(f"{filename} -> {output_path}")
        else:
            cls.error(f"{filename}: {error}")
    
    @classmethod
    def progress(cls, current: int, total: int, label: str = ""):
        cls.debug(f"{label} {current}/{total}")