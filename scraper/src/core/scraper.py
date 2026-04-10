"""Main scraper orchestrator."""
import asyncio
from typing import Dict, List, Optional

from ..config import Config
from ..utils.logger import Logger
from .renderer import BrowserRenderer, RenderResult
from .parser import HTMLParser
from .storage import StorageManager


class Scraper:
    """Orchestrates the scraping process."""
    
    def __init__(self):
        self.renderer = BrowserRenderer()
        self.parser = HTMLParser()
        self.storage = StorageManager()
        self._semaphore: Optional[asyncio.Semaphore] = None
    
    async def __aenter__(self):
        await self.renderer.start()
        self._semaphore = asyncio.Semaphore(Config.MAX_CONCURRENT)
        return self
    
    async def __aexit__(self, *args):
        await self.renderer.stop()
    
    async def _process_url(self, url: str, category_dir) -> Dict:
        """Process a single URL with concurrency control."""
        async with self._semaphore:
            await asyncio.sleep(Config.DELAY_BETWEEN_REQUESTS)
            
            result = await self.renderer.render(url)
            file_id = self.storage.generate_id(url)
            
            if result.success and result.html:
                parsed_html = self.parser.parse(result.html)
                url_dir = self.storage.get_url_dir(category_dir, file_id)
                paths = self.storage.save_html(url_dir, result.html, parsed_html)
                
                return {
                    "url": url,
                    "id": file_id,
                    "rendered_path": f"{category_dir.name}/{file_id}/raw.html",
                    "parsed_path": f"{category_dir.name}/{file_id}/parsed.html",
                    "status": "success",
                    "error_message": None,
                    "_paths": paths
                }
            
            return {
                "url": url,
                "id": None,
                "rendered_path": None,
                "parsed_path": None,
                "status": "failed",
                "error_message": result.error
            }
    
    async def scrape_single_url(self, url: str) -> Dict:
        """Scrape a single URL."""
        Logger.info(f"Scraping: {url}")
        
        # Render first, create folder only on success
        render_result = await self.renderer.render(url)
        
        if render_result.success and render_result.html:
            single_category = self.storage.get_single_category_name()
            single_dir = self.storage.get_category_dir(single_category)
            file_id = self.storage.generate_id(url)
            parsed_html = self.parser.parse(render_result.html)
            url_dir = self.storage.get_url_dir(single_dir, file_id)
            paths = self.storage.save_html(url_dir, render_result.html, parsed_html)
            result = {
                "url": url,
                "id": file_id,
                "rendered_path": f"{single_category}/{file_id}/raw.html",
                "parsed_path": f"{single_category}/{file_id}/parsed.html",
                "status": "success",
                "error_message": None,
            }
            self.storage.save_scraper_report(single_dir, [result])
            
            Logger.url_result(url, "success", paths)
            return {"url": url, "status": "success", "paths": paths}
        
        Logger.url_result(url, "failed", error=render_result.error)
        return {"url": url, "status": "failed", "error_message": render_result.error}
    
    async def scrape_category(self, category: str, urls: List[str]) -> List[Dict]:
        """Scrape all URLs in a category."""
        Logger.sheet_start(category)
        
        category_dir = self.storage.get_category_dir(category)
        results = []
        
        tasks = [self._process_url(url, category_dir) for url in urls]
        
        completed = 0
        for coro in asyncio.as_completed(tasks):
            result = await coro
            completed += 1
            
            paths = result.pop("_paths", None)
            Logger.url_result(result["url"], result["status"], paths, result.get("error_message"))
            
            if completed % 10 == 0 or completed == len(urls):
                Logger.progress(category, completed, len(urls))
            
            results.append(result)
        
        # Save mapping
        self.storage.save_scraper_report(category_dir, results)
        
        success_count = sum(1 for r in results if r["status"] == "success")
        Logger.sheet_end(category, success_count, len(results) - success_count)
        
        return results
    
    async def scrape_all_categories(self, categories: Dict[str, List[str]]) -> Dict[str, List[Dict]]:
        """Scrape all categories."""
        all_results = {}
        
        for category, urls in categories.items():
            if urls:
                all_results[category] = await self.scrape_category(category, urls)
        
        return all_results
