"""Storage manager for predictor — prediction folders, index.jsonl, results.json."""

import asyncio
import fcntl
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from ..config import Config
from ..utils.logger import Logger


class PredictionStorage:
    """Manages /prediction folder structure, index.jsonl, and results.json."""

    def __init__(self):
        self._root = Config.PREDICTION_DIR
        self._root.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=Config.MAX_CONCURRENT)

    def get_folder(self, url: str, batch_id: Optional[str] = None) -> Path:
        """Return the prediction folder path for *url* without creating it."""
        url_id = self._url_id(url)
        return self._root / batch_id / url_id if batch_id else self._root / url_id

    def cleanup_folder(self, folder: Path) -> None:
        """Remove URL folder and empty parent batch directory leftovers."""
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)

        parent = folder.parent
        if parent != self._root and parent.exists():
            try:
                next(parent.iterdir())
            except StopIteration:
                parent.rmdir()

    def prediction_cache_hit(
        self, folder: Path, model_version: str, input_text_hash: str
    ) -> Optional[dict]:
        """Return cached result dict if model_version + hash match, else None."""
        pred_file = folder / "prediction.json"
        if not pred_file.exists():
            return None
        try:
            cached = json.loads(pred_file.read_text(encoding="utf-8"))
            cached_model_version = (
                cached.get("model_version")
                or cached.get("source", {}).get("model_version")
            )
            cached_input_hash = (
                cached.get("input_text_hash")
                or cached.get("source", {}).get("input_text_hash")
            )
            if (
                cached_model_version == model_version
                and cached_input_hash == input_text_hash
            ):
                return cached
        except Exception:
            pass
        return None

    async def save_prediction(self, folder: Path, result: dict) -> None:
        """Persist per-URL prediction.json inside its folder."""
        pred_file = folder / "prediction.json"
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            self._executor,
            pred_file.write_text,
            json.dumps(result, indent=2, ensure_ascii=False),
            "utf-8",
        )

    async def save_results(
        self,
        root: Path,
        results: List[dict],
        source_mode: str,
    ) -> str:
        """Write results.json at the batch/single root."""
        summary = _build_summary(results, source_mode)
        out_path = root / "results.json"
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            self._executor,
            out_path.write_text,
            json.dumps(summary, indent=2, ensure_ascii=False),
            "utf-8",
        )
        Logger.success(f"Results saved → {out_path}")
        return str(out_path)

    async def append_index(self, entry: dict) -> None:
        """Thread-safe append of one JSON line to index.jsonl."""
        index_path = self._root / Config.INDEX_FILE
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            self._executor, self._append_index_sync, index_path, entry
        )

    @staticmethod
    def _url_id(url: str) -> str:
        import hashlib

        return hashlib.md5(url.encode()).hexdigest()[:8]

    @staticmethod
    def _append_index_sync(index_path: Path, entry: dict) -> None:
        """Write one JSONL line with an exclusive file lock."""
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with open(index_path, "a", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.write(line)
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


def _build_summary(results: List[dict], source_mode: str) -> dict:
    """Build the prediction stats summary written to results.json."""
    total = len(results)
    succeeded = [r for r in results if r.get("status") == "success"]
    failed = [r for r in results if r.get("status") != "success"]
    flagged = [r for r in succeeded if r.get("review", {}).get("requires_review")]
    auto_accepted = [r for r in succeeded if r.get("review", {}).get("auto_accept")]

    per_url = []
    for r in results:
        if r.get("status") != "success":
            per_url.append(
                {
                    "url": r.get("source_url", ""),
                    "url_id": r.get("url_id", ""),
                    "status": "failed",
                    "error": r.get("error", "unknown"),
                }
            )
            continue

        clf = r.get("classification", {})
        rev = r.get("review", {})
        top = clf.get("ranked_predictions", [{}])[0]
        assigned_category = clf.get("predicted_category") or top.get("category", "")

        per_url.append(
            {
                "url": r.get("source_url", ""),
                "url_id": r.get("url_id", ""),
                "status": "success",
                "predicted_category": assigned_category,
                "confidence_score": top.get("confidence_score", 0.0),
                "score_margin": clf.get("score_margin", 0.0),
                "multi_category_risk": clf.get("multi_category_risk", False),
                "outlier_score": rev.get("outlier_score", -1.0),
                "requires_review": rev.get("requires_review", False),
                "review_reasons": rev.get("review_reasons", []),
                "auto_accept": rev.get("auto_accept", True),
                "extraction_quality": r.get("content_quality", {}).get(
                    "extraction_quality", ""
                ),
                "language_detected": r.get("content_quality", {}).get(
                    "language_detected", ""
                ),
                "model_version": r.get("model_version", ""),
                "folder_url": r.get("source", {}).get("folder_url", ""),
                "cache_hit": r.get("cache_hit", False),
            }
        )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_mode": source_mode,
        "stats": {
            "total": total,
            "succeeded": len(succeeded),
            "failed": len(failed),
            "auto_accepted": len(auto_accepted),
            "flagged_review": len(flagged),
        },
        "results": per_url,
    }
