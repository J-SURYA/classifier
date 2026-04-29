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
    
    def save_report(self, train_result: TrainResult, splits: List[CategorySplit], version: str) -> str:
        """Build and write trainer_{version}.json and update latest.json."""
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
            "version": version,
            "timestamp": datetime.now().isoformat(),
            "model_file": f"models/{Config.MODEL_FILE_TEMPLATE.format(version=version)}",
            "sbert_model": Config.SBERT_MODEL,
            "split_ratio": {"train": Config.TRAIN_RATIO, "test": round(1 - Config.TRAIN_RATIO, 2)},
            "stats": {
                "categories": len(splits),
                "total_train": train_result.train_count,
                "total_test": train_result.test_count,
                "accuracy": round(train_result.accuracy, 4),
                "raw_accuracy": round(train_result.raw_accuracy, 4),
                "postprocessed_accuracy": round(train_result.postprocessed_accuracy, 4),
                "total_train_seconds": round(train_result.total_train_seconds, 4),
            },
            "classification_report": train_result.classification_report,
            "confusion_matrix": train_result.confusion_matrix,
            "categories": train_result.categories,
            "postprocess_params": train_result.postprocess_params,
            "per_category": per_category,
            "test_results": train_result.test_results,
        }
        
        report_file = Config.REPORT_FILE_TEMPLATE.format(version=version)
        report_path = self.models_dir / report_file
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )

        latest = {
            "version": version,
            "model_file": f"models/{Config.MODEL_FILE_TEMPLATE.format(version=version)}",
            "report_file": f"models/{report_file}",
            "accuracy": round(train_result.accuracy, 4),
            "timestamp": datetime.now().isoformat(),
        }
        latest_path = self.models_dir / Config.LATEST_FILE
        latest_path.write_text(json.dumps(latest, indent=2), encoding="utf-8")

        self._prune_old_versions()
        
        Logger.success(f"Report saved → {report_path}")
        return str(report_path)

    def _prune_old_versions(self) -> None:
        """Keep only the latest N versioned model/report pairs."""
        pkls = sorted(self.models_dir.glob("classifier_v*.pkl"), key=lambda p: p.name)
        excess = len(pkls) - Config.MAX_MODEL_VERSIONS
        if excess <= 0:
            return

        for pkl in pkls[:excess]:
            version = pkl.stem[len("classifier_"):]
            pkl.unlink(missing_ok=True)
            report = self.models_dir / Config.REPORT_FILE_TEMPLATE.format(version=version)
            report.unlink(missing_ok=True)
            Logger.info(f"Pruned old version: {version}")