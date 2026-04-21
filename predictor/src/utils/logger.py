"""Logging utilities for the predictor system."""

import logging

from rich.console import Console
from rich.panel import Panel

from ..config import Config

console = Console()


class Logger:
    _initialized = False

    @classmethod
    def _setup(cls):
        if cls._initialized:
            return
        Config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=getattr(logging, Config.LOG_LEVEL),
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(Config.LOG_FILE, encoding="utf-8")],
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
    def success(cls, message: str):
        cls._setup()
        logging.info(message)
        console.print(f"[green]  ✓  {message}[/green]")

    @classmethod
    def debug(cls, message: str):
        cls._setup()
        logging.debug(message)
        console.print(f"[dim]  ▸  {message}[/dim]")

    @classmethod
    def section(cls, title: str):
        console.print(Panel(f"[bold]{title}[/bold]", expand=False))

    @classmethod
    def url_start(cls, url: str):
        cls.info(f"Processing: {url}")

    @classmethod
    def url_done(cls, url: str, category: str, confidence: float):
        cls.success(f"{url} → {category} ({confidence:.2%})")

    @classmethod
    def url_failed(cls, url: str, reason: str):
        cls.error(f"{url} — {reason}")
