"""Data loader for training system."""
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import Config
from ..utils.logger import Logger
from .chunker import TextChunker


@dataclass
class Page:
    """Single labelled page."""
    file_id: str
    url: str
    category: str
    text: str
    txt_path: str
    json_path: str
    split: str
    word_count: int
    chunks: List[str] = field(default_factory=list)
    chunk_count: int = 1


@dataclass
class CategorySplit:
    """Train/test split result for one category."""
    category: str
    total: int
    skipped: int
    train: List[Page] = field(default_factory=list)
    test: List[Page] = field(default_factory=list)


class DataLoader:
    """Loads and splits extracted data for categories."""
    
    def __init__(self):
        self.output_dir = Config.OUTPUT_DIR
        self.chunker = TextChunker(
            chunk_size=Config.CHUNK_SIZE,
            overlap=Config.CHUNK_OVERLAP,
            max_chunks=Config.MAX_CHUNKS_PER_PAGE
        )
        random.seed(Config.RANDOM_SEED)
    
    def load_all(self) -> List[CategorySplit]:
        """Walk every category directory, read extractor.json, split."""
        splits = []
        
        for category_dir in sorted(self.output_dir.iterdir()):
            if not category_dir.is_dir():
                continue

            if not self._has_page_subfolders(category_dir):
                Logger.info(f"Skipping non-category folder: {category_dir.name}")
                continue
            
            report_path = category_dir / Config.EXTRACTOR_REPORT
            if not report_path.exists():
                Logger.warning(f"No extractor.json in {category_dir.name} — skipping")
                continue
            
            split = self._load_category(category_dir, report_path)
            if split is None:
                continue
            
            splits.append(split)
        
        if not splits:
            Logger.error("No categories found. Run extractor first.")
            return []

        return splits
    
    def load_category(self, category: str) -> Optional[CategorySplit]:
        """Load and split a single named category."""
        category_dir = self.output_dir / category
        if not category_dir.exists():
            Logger.error(f"Category directory not found: {category}")
            return None

        if not self._has_page_subfolders(category_dir):
            Logger.warning(f"'{category}' is not a category folder and will be skipped.")
            return None
        
        report_path = category_dir / Config.EXTRACTOR_REPORT
        if not report_path.exists():
            Logger.error(f"extractor.json not found for category: {category}")
            return None
        
        return self._load_category(category_dir, report_path)
    
    def _load_category(self, category_dir: Path, report_path: Path) -> Optional[CategorySplit]:
        """Read extractor.json, filter, shuffle, split, load texts."""
        try:
            report = json.loads(report_path.read_text(encoding='utf-8'))
        except Exception as e:
            Logger.error(f"Failed to read {report_path}: {e}")
            return None
        
        category = report.get("category", category_dir.name)
        all_files = [f for f in report.get("files", []) if f.get("status") == "success"]
        
        Logger.category_start(category, len(all_files))
        
        loaded = []
        skipped = 0
        
        for entry in all_files:
            file_id = entry.get("file_id", "")
            url = entry.get("url", "")
            txt_path = category_dir / file_id / Config.EXTRACTED_TEXT
            
            if not txt_path.exists():
                skipped += 1
                continue
            
            text = txt_path.read_text(encoding='utf-8').strip()
            word_count = len(text.split())
            
            if word_count < Config.MIN_CONTENT_WORDS:
                skipped += 1
                continue
            
            json_path = entry.get("output_paths", {}).get("json", "")
            if not json_path:
                json_path = str(category_dir / file_id / Config.EXTRACTED_JSON)

            page = self._create_page(
                file_id,
                url,
                category,
                text,
                str(txt_path),
                json_path,
                word_count,
            )
            loaded.append(page)
        
        if not loaded:
            Logger.warning(f"{category}: no usable pages after filtering")
            return None

        if len(loaded) < Config.MIN_USABLE_PAGES_PER_CATEGORY:
            Logger.warning(
                f"{category}: only {len(loaded)} usable pages; minimum required is "
                f"{Config.MIN_USABLE_PAGES_PER_CATEGORY}. Skipping category."
            )
            return None
        
        random.shuffle(loaded)
        split_idx = max(1, round(len(loaded) * Config.TRAIN_RATIO))
        train_raw = loaded[:split_idx]
        test_raw = loaded[split_idx:]
        
        train_pages = [self._convert_to_page(p, category, "train") for p in train_raw]
        test_pages = [self._convert_to_page(p, category, "test") for p in test_raw]
        
        split = CategorySplit(
            category=category,
            total=len(all_files),
            skipped=skipped,
            train=train_pages,
            test=test_pages,
        )
        
        total_chunks_train = sum(p.chunk_count for p in train_pages)
        total_chunks_test = sum(p.chunk_count for p in test_pages)
        Logger.info(f"Chunking: {total_chunks_train} train chunks, {total_chunks_test} test chunks")
        
        Logger.category_end(category, len(train_pages), len(test_pages), skipped)
        return split

    def _create_page(self, file_id: str, url: str, category: str, 
                     text: str, txt_path: str, json_path: str, word_count: int) -> dict:
        """Create page dict."""
        if Config.ENABLE_CHUNKING and word_count > Config.CHUNK_SIZE:
            chunks = self.chunker.chunk_text(text)
            chunk_count = len(chunks)
        else:
            chunks = [text]
            chunk_count = 1
        
        return {
            "file_id": file_id,
            "url": url,
            "category": category,
            "text": text,
            "txt_path": txt_path,
            "json_path": json_path,
            "word_count": word_count,
            "chunks": chunks,
            "chunk_count": chunk_count
        }
    
    @staticmethod
    def _has_page_subfolders(category_dir: Path) -> bool:
        """Category directories must contain at least the minimum number of page folders."""
        page_folder_count = sum(1 for child in category_dir.iterdir() if child.is_dir())
        return page_folder_count >= Config.MIN_USABLE_PAGES_PER_CATEGORY
    
    @staticmethod
    def _convert_to_page(d: dict, category: str, split: str) -> Page:
        return Page(
            file_id=d["file_id"],
            url=d["url"],
            category=category,
            text=d["text"],
            txt_path=d["txt_path"],
            json_path=d.get("json_path", ""),
            split=split,
            word_count=d["word_count"],
            chunks=d["chunks"],
            chunk_count=d["chunk_count"]
        )