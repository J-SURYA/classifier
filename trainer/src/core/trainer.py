"""Main trainer orchestrator."""
from typing import List, Optional

from ..config import Config
from ..utils.logger import Logger
from .data_loader import DataLoader, CategorySplit, Page
from .model_trainer import ModelTrainer
from .storage import TrainerStorage


class Trainer:
    """Orchestrates data loading, model training, and report saving."""
    
    def __init__(self):
        self.loader = DataLoader()
        self.storage = TrainerStorage()
    
    def train_all(self) -> Optional[str]:
        """Train on all categories found in output directory."""
        Logger.section("Loading data from all categories")
        
        if Config.ENABLE_CHUNKING:
            Logger.info(f"Chunking enabled: {Config.CHUNK_SIZE} words per chunk, "
                       f"{Config.CHUNK_OVERLAP} words overlap")
        
        splits = self.loader.load_all()

        if not splits:
            Logger.error("No training data found. Aborting.")
            return None

        # splits = self._balance_splits(splits)
        train_pages, test_pages = self._flatten_splits(splits)

        if not train_pages:
            Logger.error("No training data found after balancing. Aborting.")
            return None
        
        return self._run(train_pages, test_pages, splits)
    
    def train_categories(self, categories: List[str]) -> Optional[str]:
        """Train on specific subset of categories."""
        Logger.section(f"Loading data for: {', '.join(categories)}")
        
        if Config.ENABLE_CHUNKING:
            Logger.info(f"Chunking enabled: {Config.CHUNK_SIZE} words per chunk, "
                       f"{Config.CHUNK_OVERLAP} words overlap")
        
        splits = []
        for cat in categories:
            split = self.loader.load_category(cat)
            if split and (split.train or split.test):
                splits.append(split)
        
        if not splits:
            Logger.error("No usable data found for specified categories.")
            return None

        # splits = self._balance_splits(splits)
        train_pages, test_pages = self._flatten_splits(splits)

        if not train_pages:
            Logger.error("No training data found after balancing. Aborting.")
            return None
        
        return self._run(train_pages, test_pages, splits)

    def _balance_splits(self, splits: List[CategorySplit]) -> List[CategorySplit]:
        """Downsample each category to identical train/test counts."""
        if len(splits) <= 1:
            return splits

        min_train = min(len(s.train) for s in splits)
        min_test = min(len(s.test) for s in splits)

        if min_train == 0:
            Logger.error("Cannot balance categories: at least one category has zero training pages.")
            return splits

        if min_test == 0:
            Logger.warning("At least one category has zero test pages; balancing only training pages.")

        for s in splits:
            s.train = s.train[:min_train]
            if min_test > 0:
                s.test = s.test[:min_test]

        if min_test > 0:
            Logger.info(
                f"Balanced dataset to {min_train} train and {min_test} test pages per category."
            )
        else:
            Logger.info(f"Balanced dataset to {min_train} train pages per category.")

        return splits

    @staticmethod
    def _flatten_splits(splits: List[CategorySplit]) -> tuple[List[Page], List[Page]]:
        """Flatten category splits into train/test page lists."""
        train_pages = [p for s in splits for p in s.train]
        test_pages = [p for s in splits for p in s.test]
        return train_pages, test_pages
    
    def _run(self, train_pages, test_pages, splits) -> Optional[str]:
        """Shared training pipeline."""
        train_categories = sorted({p.category for p in train_pages})
        if len(train_categories) < 2:
            Logger.error(
                "Need at least 2 categories for training; "
                f"got {len(train_categories)}: {', '.join(train_categories) or 'none'}."
            )
            Logger.warning("Use mode 2 with multiple categories, e.g. 'FAQs,Portfolios'.")
            return None

        total_pages = len(train_pages) + len(test_pages)
        
        if Config.ENABLE_CHUNKING:
            total_chunks = sum(p.chunk_count for p in train_pages) + sum(p.chunk_count for p in test_pages)
            Logger.training_start(len(splits), total_pages)
            Logger.info(f"Total chunks to encode: {total_chunks}")
        else:
            Logger.training_start(len(splits), total_pages)
        
        mt = ModelTrainer()
        result = mt.train(train_pages, test_pages)
        
        if result is None:
            Logger.error("Training failed.")
            return None
        
        version = mt.generate_version(result.accuracy)
        result.version = version

        model_path = mt.save(Config.MODELS_DIR, version)
        result.model_path = model_path
        
        report_path = self.storage.save_report(result, splits, version)
        
        Logger.training_end(result.accuracy, model_path)
        return model_path