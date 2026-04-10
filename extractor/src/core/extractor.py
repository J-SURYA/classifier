"""Main extraction orchestrator."""
import asyncio
from pathlib import Path
from typing import Dict, List, Optional
import json
from concurrent.futures import ThreadPoolExecutor

from ..config import Config
from ..utils.logger import Logger
from .document_extractor import DocumentExtractor
from .storage import ExtractionStorage


class Extractor:
    """Orchestrates the extraction process."""
    
    def __init__(self):
        self.storage = ExtractionStorage()
        self.executor = ThreadPoolExecutor(max_workers=Config.MAX_CONCURRENT)
    
    def _extract_parsed_file(self, file_path: Path, url: str = "", file_id: str = "") -> Dict:
        """Extract content from a single parsed HTML file."""
        try:
            html_content = file_path.read_text(encoding='utf-8')
            
            # Use file stem as ID if not provided
            if not file_id:
                file_id = file_path.stem.replace('_parsed', '')
            
            extractor = DocumentExtractor(html_content, url, file_id)
            extracted_data = extractor.extract()
            
            return {
                "status": "success",
                "data": extracted_data,
                "error": None
            }
            
        except Exception as e:
            Logger.error(f"Failed to extract {file_path}: {e}")
            return {
                "status": "failed",
                "data": None,
                "error": str(e)
            }
    
    async def _extract_parsed_file_async(self, file_path: Path, url: str = "", file_id: str = "") -> Dict:
        """Async wrapper for file extraction."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor,
            self._extract_parsed_file,
            file_path, url, file_id
        )
    
    def _get_url_from_mapping(self, category_dir: Path, file_id: str) -> Optional[str]:
        """Get URL from scraper.json if available."""
        mapping_path = category_dir / Config.SCRAPER_REPORT
        if mapping_path.exists():
            try:
                mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
                for item in mapping.get('data', []):
                    if item.get('id') == file_id:
                        return item.get('url')
            except:
                pass
        return None
    
    async def extract_category(self, category: str) -> List[Dict]:
        """Extract all parsed files in a category asynchronously."""
        Logger.category_start(category)
        
        # Find category directory in unified output
        category_dir = Config.OUTPUT_DIR / category
        if not category_dir.exists():
            Logger.error(f"Category directory not found: {category_dir}")
            return []
        
        # Find all parsed HTML files in URL sub-directories
        parsed_files = [p for p in category_dir.glob(f"*/{Config.PARSED_FILE}") if p.is_file()]
        
        if not parsed_files:
            Logger.warning(f"No parsed files found in {category}")
            return []
        
        Logger.info(f"Found {len(parsed_files)} parsed files to extract")
        
        # Ensure category directory exists
        extracted_category_dir = self.storage.get_category_dir(category)
        
        # Process files with concurrency
        semaphore = asyncio.Semaphore(Config.MAX_CONCURRENT)
        
        async def process_file(file_path: Path):
            async with semaphore:
                # URL folder name is the file ID
                file_id = file_path.parent.name
                
                # Try to get URL from mapping
                url = self._get_url_from_mapping(category_dir, file_id)
                
                # Extract content
                extraction_result = await self._extract_parsed_file_async(file_path, url, file_id)
                
                if extraction_result["status"] == "success":
                    # Save extracted data
                    output_paths = self.storage.save_extraction(
                        file_path.parent,
                        extraction_result["data"]
                    )
                    
                    result = {
                        "file_id": file_id,
                        "original_file": str(file_path),
                        "url": url,
                        "status": "success",
                        "output_paths": output_paths,
                        "statistics": extraction_result["data"]["statistics"]
                    }
                    
                    Logger.file_result(
                        f"{file_id}/{file_path.name}",
                        "success",
                        output_paths['json']
                    )
                else:
                    result = {
                        "file_id": file_id,
                        "original_file": str(file_path),
                        "url": url,
                        "status": "failed",
                        "error": extraction_result["error"]
                    }
                    
                    Logger.file_result(
                        f"{file_id}/{file_path.name}",
                        "failed",
                        error=extraction_result["error"]
                    )
                
                return result
        
        # Process all files concurrently
        tasks = [process_file(file_path) for file_path in parsed_files]
        results = await asyncio.gather(*tasks)
        
        # Save category extraction report
        self.storage.save_extractor_report(extracted_category_dir, results)
        
        success_count = sum(1 for r in results if r["status"] == "success")
        Logger.category_end(category, success_count, len(results) - success_count)
        
        return results
    
    async def extract_all_categories(self) -> Dict[str, List[Dict]]:
        """Extract all categories found in output directory asynchronously."""
        all_results = {}
        
        # Find all category directories in output
        if not Config.OUTPUT_DIR.exists():
            Logger.error(f"Output directory not found: {Config.OUTPUT_DIR}")
            return all_results
        
        categories = [
            d for d in Config.OUTPUT_DIR.iterdir()
            if d.is_dir() and (
                (d / Config.SCRAPER_REPORT).exists()
                or any(p.is_file() for p in d.glob(f"*/{Config.PARSED_FILE}"))
            )
        ]
        
        if not categories:
            Logger.warning(f"No categories found in {Config.OUTPUT_DIR}")
            return all_results
        
        Logger.info(f"Found {len(categories)} categories to process")
        
        # Process categories concurrently
        semaphore = asyncio.Semaphore(Config.MAX_CONCURRENT_CATEGORIES)
        
        async def process_category(category_dir: Path):
            async with semaphore:
                category = category_dir.name
                results = await self.extract_category(category)
                return category, results
        
        tasks = [process_category(category_dir) for category_dir in categories]
        category_results = await asyncio.gather(*tasks)
        
        for category, results in category_results:
            if results:
                all_results[category] = results
        
        return all_results
    
    def extract_category_sync(self, category: str) -> List[Dict]:
        """Synchronous wrapper for extract_category."""
        try:
            loop = asyncio.get_running_loop()
            # If we're already in an event loop, create a new one in a thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, self.extract_category(category))
                return future.result()
        except RuntimeError:
            # No running event loop, we can use asyncio.run
            return asyncio.run(self.extract_category(category))
    
    def extract_all_categories_sync(self) -> Dict[str, List[Dict]]:
        """Synchronous wrapper for extract_all_categories."""
        try:
            loop = asyncio.get_running_loop()
            # If we're already in an event loop, create a new one in a thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, self.extract_all_categories())
                return future.result()
        except RuntimeError:
            # No running event loop, we can use asyncio.run
            return asyncio.run(self.extract_all_categories())
    
    def extract_single_file(self, file_path: str) -> Dict:
        """Extract a single parsed file (synchronous)."""
        path = Path(file_path)
        
        if not path.exists():
            Logger.error(f"File not found: {file_path}")
            return {"status": "failed", "error": "File not found"}
        
        if path.name != Config.PARSED_FILE:
            Logger.warning(f"File doesn't follow parsed.html naming convention: {file_path}")
        
        Logger.info(f"Extracting single file: {path.name}")
        
        extraction_result = self._extract_parsed_file(path)
        
        if extraction_result["status"] == "success":
            # Save beside parsed.html in URL folder
            file_id = path.parent.name
            output_paths = self.storage.save_extraction(
                path.parent,
                extraction_result["data"]
            )
            
            Logger.file_result(path.name, "success", output_paths['json'])
            
            return {
                "status": "success",
                "output_paths": output_paths,
                "statistics": extraction_result["data"]["statistics"]
            }
        else:
            Logger.file_result(path.name, "failed", error=extraction_result["error"])
            return {"status": "failed", "error": extraction_result["error"]}