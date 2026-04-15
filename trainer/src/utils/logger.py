"""Logging utilities for the trainer system."""
import logging

from rich.console import Console
from rich.panel import Panel

from ..config import Config

console = Console()


class Logger:
    """Simple logging utility."""
    
    _initialized = False
    
    @classmethod
    def _setup(cls):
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
    def category_start(cls, category: str, total: int):
        cls.info(f"{'='*60}")
        cls.info(f"Processing category: {category} ({total} pages)")
        cls.info(f"{'='*60}")
    
    @classmethod
    def category_end(cls, category: str, train: int, test: int, skipped: int):
        cls.info(f"Category '{category}' complete: train={train}, test={test}, skipped={skipped}")
    
    @classmethod
    def training_start(cls, categories: int, total_pages: int):
        cls.section(f"Training on {categories} categories · {total_pages} pages")
    
    @classmethod
    def training_end(cls, accuracy: float, model_path: str):
        cls.success(f"Training complete! Accuracy: {accuracy:.2%}")
        cls.success(f"Model saved: {model_path}")