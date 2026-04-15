"""Storage manager for trainer outputs."""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from ..config import Config
from ..core.data_loader import CategorySplit
from ..core.model_trainer import TrainResult
from ..utils.logger import Logger


class TrainerStorage:
    """Handles storage of training outputs."""
    
    def __init__(self):
        self.models_dir = Config.MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)
    
    def save_report(self, train_result: TrainResult, splits: List[CategorySplit]) -> str:
        """Build and write trainer.json."""
        per_category = []
        
        for s in splits:
            per_category.append({
                "category": s.category,
                "total_in_extractor": s.total,
                "skipped": s.skipped,
                "usable": len(s.train) + len(s.test),
                "train": len(s.train),
                "test": len(s.test),
                "train_pages": [
                    {"file_id": p.file_id, "url": p.url, "word_count": p.word_count}
                    for p in s.train
                ],
                "test_pages": [
                    {"file_id": p.file_id, "url": p.url, "word_count": p.word_count}
                    for p in s.test
                ],
            })
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "model_file": train_result.model_path,
            "sbert_model": Config.SBERT_MODEL,
            "split_ratio": {"train": Config.TRAIN_RATIO, "test": round(1 - Config.TRAIN_RATIO, 2)},
            "stats": {
                "categories": len(splits),
                "total_train": train_result.train_count,
                "total_test": train_result.test_count,
                "accuracy": round(train_result.accuracy, 4),
            },
            "classification_report": train_result.classification_report,
            "confusion_matrix": train_result.confusion_matrix,
            "categories": train_result.categories,
            "per_category": per_category,
        }
        
        report_path = self.models_dir / Config.TRAINER_REPORT
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )
        
        Logger.success(f"Report saved → {report_path}")
        return str(report_path)