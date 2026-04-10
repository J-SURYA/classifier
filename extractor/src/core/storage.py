"""Storage manager for extracted content."""
import json
from pathlib import Path
from typing import Dict, List
from datetime import datetime

from ..config import Config


class ExtractionStorage:
    """Handles storage of extracted content."""
    
    def __init__(self):
        self.output_dir = Config.OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def get_category_dir(self, category: str) -> Path:
        """Get category directory in the unified output structure."""
        category_dir = self.output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        return category_dir
    
    def save_extraction(self, url_dir: Path,
                        extracted_data: Dict) -> Dict[str, str]:
        """Save extracted data as JSON and TXT files in URL directory."""
        # Save JSON (structured)
        json_path = url_dir / "data.json"
        json_path.write_text(
            json.dumps(extracted_data, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )
        
        # Save TXT (plain text)
        txt_path = url_dir / "data.txt"
        txt_path.write_text(extracted_data['full_text'], encoding='utf-8')
        
        return {
            'json': str(json_path),
            'txt': str(txt_path)
        }
    
    def save_extractor_report(self, category_dir: Path, results: List[Dict]):
        """Save extraction report for a category."""
        success_count = sum(1 for r in results if r["status"] == "success")
        failed_count = len(results) - success_count
        
        mapping = {
            "timestamp": datetime.now().isoformat(),
            "category": category_dir.name,
            "stats": {
                "total": len(results),
                "success": success_count,
                "failed": failed_count
            },
            "files": results
        }
        
        mapping_path = category_dir / Config.EXTRACTOR_REPORT
        mapping_path.write_text(
            json.dumps(mapping, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )
        return mapping_path