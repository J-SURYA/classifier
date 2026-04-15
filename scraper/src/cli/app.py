"""CLI application using Typer."""
import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.prompt import Prompt, IntPrompt

from ..core.excel_reader import ExcelReader
from ..core.scraper import Scraper
from ..utils.logger import Logger
from ..config import Config

app = typer.Typer(help="Web Scraper CLI - Scrape URLs with JavaScript rendering")
console = Console()


def _completion_message(mode: int) -> str:
    """Return a mode-specific completion message."""
    if mode == 1:
        return "[bold green]✓ Single URL scraping completed![/bold green]"
    if mode == 2:
        return "[bold green]✓ Category scraping completed![/bold green]"
    if mode == 3:
        return "[bold green]✓ All categories scraping completed![/bold green]"
    if mode == 4:
        return "[bold green]✓ Configuration check completed![/bold green]"
    return "[bold green]✓ Operation completed![/bold green]"


def get_excel_path() -> str:
    """Find Excel file or prompt user."""
    data_dir = Config.DATA_DIR
    
    if data_dir.exists():
        xlsx_files = list(data_dir.glob("*.xlsx"))
        if xlsx_files:
            if len(xlsx_files) == 1:
                return str(xlsx_files[0])
            
            console.print("\n[bold]Available Excel files:[/bold]")
            for i, f in enumerate(xlsx_files, 1):
                console.print(f"  {i}. {f.name}")
            
            choice = IntPrompt.ask("Select file", default=1)
            return str(xlsx_files[choice - 1])
    
    return Prompt.ask("Enter Excel file path")


async def run_single_url_mode():
    """Handle single URL scraping."""
    url = Prompt.ask("\nEnter URL to scrape")
    
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    
    async with Scraper() as scraper:
        await scraper.scrape_single_url(url)


async def run_category_mode(excel_path: str):
    """Handle specific category scraping."""
    reader = ExcelReader(excel_path)
    
    console.print("\n[bold]Available categories (sheets):[/bold]")
    for i, sheet in enumerate(reader.sheet_names, 1):
        urls = reader.get_urls(sheet)
        # Check if already scraped
        scraped_dir = Config.OUTPUT_DIR / sheet
        status = "[yellow](scraped)[/yellow]" if scraped_dir.exists() else ""
        console.print(f"  {i}. {sheet} ({len(urls)} URLs) {status}")
    
    choice = IntPrompt.ask("\nSelect category", default=1)
    selected_sheet = reader.sheet_names[choice - 1]
    urls = reader.get_urls(selected_sheet)
    
    if not urls:
        Logger.warning(f"No URLs found in {selected_sheet}")
        return
    
    # Check if already scraped
    scraped_dir = Config.OUTPUT_DIR / selected_sheet
    if scraped_dir.exists() and any(d.is_dir() for d in scraped_dir.iterdir()):
        console.print(f"\n[yellow]There is an existing category '{selected_sheet}' that was already scraped.[/yellow]")
        action = Prompt.ask("Overwrite existing data?", choices=["y", "n"], default="n")
        if action == "n":
            console.print("Skipping...")
            return
    
    async with Scraper() as scraper:
        await scraper.scrape_category(selected_sheet, urls)


async def run_all_categories_mode(excel_path: str):
    """Handle all categories scraping."""
    reader = ExcelReader(excel_path)
    categories = reader.get_all_categories()
    
    total_urls = sum(len(urls) for urls in categories.values())
    console.print(f"\n[bold]Found {len(categories)} categories with {total_urls} total URLs[/bold]")
    
    async with Scraper() as scraper:
        await scraper.scrape_all_categories(categories)


def run_interactive_loop():
    """Run interactive CLI loop."""
    console.print("\n[bold blue]═══ Web Scraper CLI ═══[/bold blue]\n")
    
    while True:
        console.print("[bold]Select mode:[/bold]")
        console.print("  1. Scrape single URL")
        console.print("  2. Scrape a specific category (sheet)")
        console.print("  3. Scrape all categories [dim](overwrites existing)[/dim]")
        console.print("  4. Configure directories")
        console.print("  5. Exit")
        
        mode = IntPrompt.ask("\nChoice", default=1)
        
        if mode == 5:
            console.print("\n[bold yellow]Goodbye![/bold yellow]\n")
            break
        
        if mode == 1:
            asyncio.run(run_single_url_mode())
        elif mode == 2:
            excel_path = get_excel_path()
            asyncio.run(run_category_mode(excel_path))
        elif mode == 3:
            excel_path = get_excel_path()
            asyncio.run(run_all_categories_mode(excel_path))
        elif mode == 4:
            console.print(f"\n[bold]Current configuration:[/bold]")
            console.print(f"  Data directory: {Config.DATA_DIR}")
            console.print(f"  Output directory: {Config.OUTPUT_DIR}")

            change_data = Prompt.ask("\nChange data directory?", choices=["y", "n"], default="n")
            if change_data == "y":
                new_data = Prompt.ask("New data directory", default=str(Config.DATA_DIR))
                Config.DATA_DIR = Path(new_data)
                console.print(f"[green]Updated data directory to: {Config.DATA_DIR}[/green]")

            change_output = Prompt.ask("Change output directory?", choices=["y", "n"], default="n")
            if change_output == "y":
                new_output = Prompt.ask("New output directory", default=str(Config.OUTPUT_DIR))
                Config.OUTPUT_DIR = Path(new_output)
                console.print(f"[green]Updated output directory to: {Config.OUTPUT_DIR}[/green]")
        else:
            Logger.error("Invalid mode selected")
            continue
        
        console.print(f"\n{_completion_message(mode)}\n")


@app.command()
def main(
    mode: Optional[int] = typer.Option(None, "--mode", "-m", help="Mode: 1=single, 2=category, 3=all, 4=config, 5=exit"),
    url: Optional[str] = typer.Option(None, "--url", "-u", help="URL for single mode"),
    excel: Optional[str] = typer.Option(None, "--excel", "-e", help="Excel file path"),
    category: Optional[str] = typer.Option(None, "--category", "-c", help="Category name"),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", "-d", help="Directory containing Excel files"),
    scraped_dir: Optional[Path] = typer.Option(None, "--scraped-dir", "-o", help="Output root directory for category/url data")
):
    """Web Scraper - Extract rendered HTML from URLs."""

    if data_dir:
        Config.DATA_DIR = data_dir
    if scraped_dir:
        Config.OUTPUT_DIR = scraped_dir
    
    # Interactive loop if no arguments provided
    if mode is None:
        run_interactive_loop()
        return
    
    console.print("\n[bold blue]═══ Web Scraper CLI ═══[/bold blue]\n")
    
    if mode == 1:
        if url:
            async def run():
                target = url if url.startswith(("http://", "https://")) else "https://" + url
                async with Scraper() as scraper:
                    await scraper.scrape_single_url(target)
            asyncio.run(run())
        else:
            asyncio.run(run_single_url_mode())
    
    elif mode == 2:
        excel_path = excel or get_excel_path()
        
        if category:
            reader = ExcelReader(excel_path)
            urls = reader.get_urls(category)
            
            async def run():
                async with Scraper() as scraper:
                    await scraper.scrape_category(category, urls)
            asyncio.run(run())
        else:
            asyncio.run(run_category_mode(excel_path))
    
    elif mode == 3:
        excel_path = excel or get_excel_path()
        asyncio.run(run_all_categories_mode(excel_path))

    elif mode == 4:
        console.print(f"\n[bold]Current configuration:[/bold]")
        console.print(f"  Data directory: {Config.DATA_DIR}")
        console.print(f"  Output directory: {Config.OUTPUT_DIR}")

        change_data = Prompt.ask("\nChange data directory?", choices=["y", "n"], default="n")
        if change_data == "y":
            new_data = Prompt.ask("New data directory", default=str(Config.DATA_DIR))
            Config.DATA_DIR = Path(new_data)
            console.print(f"[green]Updated data directory to: {Config.DATA_DIR}[/green]")

        change_output = Prompt.ask("Change output directory?", choices=["y", "n"], default="n")
        if change_output == "y":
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
