"""Storage manager for saving scraped content."""
import json
import hashlib
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from ..config import Config


class StorageManager:
    """Handles file storage operations."""
    
    def __init__(self):
        self.output_dir = Config.OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def generate_id(url: str) -> str:
        """Generate a short unique ID for a URL."""
        return hashlib.md5(url.encode()).hexdigest()[:8]
    
    def get_category_dir(self, category: str) -> Path:
        """Get or create category directory, clearing old category content."""
        category_dir = self.output_dir / category

        if category_dir.exists():
            shutil.rmtree(category_dir)

        category_dir.mkdir(parents=True, exist_ok=True)
        return category_dir

    def get_url_dir(self, category_dir: Path, file_id: str) -> Path:
        """Get or create URL directory inside category directory."""
        url_dir = category_dir / file_id
        url_dir.mkdir(parents=True, exist_ok=True)
        return url_dir
    
    def get_single_category_name(self) -> str:
        """Generate category-style folder name for single URL mode."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"single_{timestamp}"
    
    def save_html(self, url_dir: Path, rendered: str, parsed: str) -> Dict[str, str]:
        """Save rendered and parsed HTML files."""
        rendered_path = url_dir / "raw.html"
        parsed_path = url_dir / "parsed.html"
        
        rendered_path.write_text(rendered, encoding="utf-8")
        parsed_path.write_text(parsed, encoding="utf-8")
        
        return {
            "rendered": str(rendered_path),
            "parsed": str(parsed_path)
        }
    
    def save_scraper_report(self, category_dir: Path, results: List[Dict]):
        """Save scraper.json for a category."""
        success_count = sum(1 for r in results if r["status"] == "success")
        failed_count = len(results) - success_count
        
        mapping = {
            "category": category_dir.name,
            "stats": {
                "total": len(results),
                "success": success_count,
                "failed": failed_count
            },
            "data": results
        }
        
        mapping_path = category_dir / "scraper.json"
        mapping_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
