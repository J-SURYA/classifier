"""Excel file reader module."""
from pathlib import Path
from typing import Dict, List

import pandas as pd


class ExcelReader:
    """Reads and parses Excel files containing URLs."""
    
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"Excel file not found: {file_path}")
        
        self._excel = pd.ExcelFile(self.file_path)
    
    @property
    def sheet_names(self) -> List[str]:
        return self._excel.sheet_names
    
    def get_urls(self, sheet_name: str) -> List[str]:
        """Extract URLs from a specific sheet."""
        df = pd.read_excel(self._excel, sheet_name=sheet_name)
        
        urls = []
        # Check for 'URL' column first
        if 'URL' in df.columns:
            for val in df['URL'].dropna():
                val_str = str(val).strip()
                if val_str.startswith(('http://', 'https://')):
                    urls.append(val_str)
        else:
            # Fallback: scan all columns for URLs
            for col in df.columns:
                for val in df[col].dropna():
                    val_str = str(val).strip()
                    if val_str.startswith(('http://', 'https://')):
                        urls.append(val_str)
        
        return urls
    
    def get_all_categories(self) -> Dict[str, List[str]]:
        """Get all URLs organized by category (sheet name)."""
        return {sheet: self.get_urls(sheet) for sheet in self.sheet_names}
