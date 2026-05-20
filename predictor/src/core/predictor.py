"""Main predictor orchestrator — fully async."""

import asyncio
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

from ..config import Config
from ..utils.logger import Logger
from ..core.model_loader import ModelLoader
from ..core.page_loader import PageLoader, PageData
from ..core.embedder import embed, embed_chunks_sync
from ..core.classifier import classify
from ..core.outlier_scorer import score_outlier
from ..core.outlier_scorer import OutlierResult
from ..core.evidence_analyzer import analyze_evidence
from ..core.quality_analyzer import analyze_quality, analyze_structure
from ..core.review_evaluator import evaluate_review
from ..core.post_processor import PostProcessor
from ..core.enhanced_post_processor import EnhancedPostProcessor
from ..core.storage import PredictionStorage


class Predictor:
    """Orchestrates the full prediction pipeline for single URLs and CSV batches."""

    def __init__(self, model_version: str = Config.DEFAULT_MODEL_VERSION):
        self.model_loader = ModelLoader()
        self.model_loader.load(model_version)
        Logger.info(f"Model load time: {self.model_loader.load_seconds:.4f}s")
        self.page_loader = PageLoader()
        self.storage = PredictionStorage()
        self.post_processor = PostProcessor(self.model_loader, Config)
        self.enhanced_post_processor = EnhancedPostProcessor(self.model_loader, Config)
        self._timing_full: List[float] = []
        self._timing_post_extract: List[float] = []

    async def predict_single(
        self,
        url: str,
        classification_rank: int = Config.DEFAULT_CLASSIFICATION_RANK,
    ) -> List[dict]:
        """Classify a single URL. Returns a list with one result dict."""
        start_idx = len(self._timing_full)
        folder = self.storage.get_folder(url)
        result = await self._predict_url(
            url, folder, "single_url", None, classification_rank
        )

        # Only successful predictions are saved
        if result.get("status") == "success":
            await self.storage.save_results(folder, [result], "single_url")
        self._log_and_reset_timings(start_idx)
        return [result]

    async def predict_csv(
        self,
        urls: List[str],
        batch_id: str,
        classification_rank: int = Config.DEFAULT_CLASSIFICATION_RANK,
    ) -> List[dict]:
        """Classify a list of URLs as a named CSV batch."""
        return await self._predict_batch(
            urls=urls,
            batch_id=batch_id,
            classification_rank=classification_rank,
            source_mode="csv",
            save_default_summary=True,
        )

    async def predict_labelled(
        self,
        urls: List[str],
        batch_id: str,
        classification_rank: int = Config.DEFAULT_CLASSIFICATION_RANK,
        save_default_summary: bool = False,
    ) -> List[dict]:
        """Classify a labelled-test URL list while preserving input order."""
        return await self._predict_batch(
            urls=urls,
            batch_id=batch_id,
            classification_rank=classification_rank,
            source_mode="labelled",
            save_default_summary=save_default_summary,
        )

    async def _predict_batch(
        self,
        urls: List[str],
        batch_id: str,
        classification_rank: int,
        source_mode: str,
        save_default_summary: bool,
    ) -> List[dict]:
        """Classify URLs in a named batch with bounded concurrency."""
        start_idx = len(self._timing_full)
        semaphore = asyncio.Semaphore(Config.MAX_CONCURRENT)
        batch_root = Config.PREDICTION_DIR / batch_id

        async def _process(idx: int, url: str) -> tuple[int, dict]:
            async with semaphore:
                folder = self.storage.get_folder(url, batch_id)
                result = await self._predict_url(
                    url, folder, source_mode, batch_id, classification_rank
                )
                return idx, result

        pairs = await asyncio.gather(*[_process(i, u) for i, u in enumerate(urls)])
        ordered = [r for _, r in sorted(pairs, key=lambda x: x[0])]

        if save_default_summary:
            await self.storage.save_results(batch_root, ordered, source_mode)
        self._log_and_reset_timings(start_idx)
        return ordered

    async def _predict_url(
        self,
        url: str,
        folder: Path,
        source_mode: str,
        batch_id: Optional[str],
        classification_rank: int,
    ) -> dict:
        """Run the full pipeline for one URL. Never raises — returns error dict on failure."""
        Logger.url_start(url)
        url_id = folder.name
        total_start = time.perf_counter()

        try:
            # Page loading (cache or live pipeline)
            page_data: PageData = await self.page_loader.load(url, folder)
            input_text_hash = hashlib.md5(page_data.text.encode()).hexdigest()

            # Prediction cache check
            cached = self.storage.prediction_cache_hit(
                folder, self.model_loader.version, input_text_hash
            )
            if cached:
                Logger.debug(f"Prediction cache hit: {url_id}")
                return cached

            # Embed
            page_embedding = await embed(page_data.text, self.model_loader)

            # Classify
            raw_classification = classify(
                page_embedding, self.model_loader, classification_rank
            )

            structured_content = page_data.data_json.get("structured_content", [])

            # Quality + Structure
            quality = analyze_quality(page_data.text, page_data.data_json)
            structure = analyze_structure(page_data.data_json)

            # Post-process (6 levels)
            processed = self.post_processor.process(
                ml_result=raw_classification,
                embedding=page_embedding,
                page_text=page_data.text,
                url=url,
                structured_content=structured_content,
                extraction_quality=quality.extraction_quality,
            )

            refined_scores, primary_flags = self.enhanced_post_processor.apply_primary_detection(
                ml_result=raw_classification,
                embedding=page_embedding,
                url=url,
                data_json=page_data.data_json,
                existing_scores=processed.all_scores,
                confidence_zone=processed.confidence_zone,
            )

            if refined_scores != processed.all_scores:
                refined_ranked = self.enhanced_post_processor._build_ranked(refined_scores)
                processed.all_scores = refined_scores
                processed.ranked_predictions = refined_ranked
                processed.category = refined_ranked[0].category if refined_ranked else ""
                processed.confidence = refined_ranked[0].confidence_score if refined_ranked else 0.0
                processed.score_margin = self.post_processor._score_margin(refined_ranked)
                if primary_flags:
                    processed.flags.extend(primary_flags)

            classification = self._classification_from_processed(
                raw=raw_classification,
                processed=processed,
                classification_rank=classification_rank,
            )

            # Outlier
            outlier = OutlierResult(
                predicted_distance=processed.predicted_distance,
                nearest_category=processed.nearest_category,
                nearest_distance=processed.nearest_distance,
                divergence=processed.divergence,
            )

            # Evidence (uses clf.coef_, centroids, decision scores)
            evidence = analyze_evidence(
                text=page_data.text,
                structured_content=structured_content,
                url=url,
                classification=raw_classification,
                model_loader=self.model_loader,
                page_embedding=page_embedding,
            )

            # Review
            review = evaluate_review(classification, quality, outlier)

            # Assemble result
            result = self._assemble(
                url,
                url_id,
                source_mode,
                batch_id,
                page_data,
                input_text_hash,
                classification,
                outlier,
                evidence,
                quality,
                structure,
                review,
                processed,
                raw_classification,
            )

            # Persist
            await self.storage.save_prediction(folder, result)
            await self.storage.append_index(
                {
                    "source_url": url,
                    "url_id": url_id,
                    "source_mode": source_mode,
                    "batch_id": batch_id or "",
                    "folder_url": str(folder),
                    "status": "success",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model_version": self.model_loader.version,
                    "input_text_hash": input_text_hash,
                }
            )

            Logger.url_done(
                url,
                processed.category,
                classification.ranked_predictions[0].confidence_score,
            )

            total_elapsed = time.perf_counter() - total_start
            no_scrape_elapsed = max(0.0, total_elapsed - page_data.scrape_seconds)
            self._timing_full.append(total_elapsed)
            self._timing_post_extract.append(no_scrape_elapsed)
            return result

        except Exception as exc:
            Logger.url_failed(url, str(exc))
            error_result = self._error_result(
                url, url_id, source_mode, batch_id, str(exc)
            )

            self.storage.cleanup_folder(folder)
            return error_result

    def _log_and_reset_timings(self, start_idx: int) -> None:
        full_slice = self._timing_full[start_idx:]
        post_slice = self._timing_post_extract[start_idx:]
        if full_slice:
            avg_full = sum(full_slice) / len(full_slice)
            Logger.info(f"Avg time per URL (scrape to output): {avg_full:.4f}s")
        if post_slice:
            avg_post = sum(post_slice) / len(post_slice)
            Logger.info(
                "Avg time per URL (extract to output, without scrape): "
                f"{avg_post:.4f}s"
            )

        if start_idx == 0:
            self._timing_full.clear()
            self._timing_post_extract.clear()
        else:
            del self._timing_full[start_idx:]
            del self._timing_post_extract[start_idx:]

    def _assemble(
        self,
        url,
        url_id,
        source_mode,
        batch_id,
        page_data,
        input_text_hash,
        classification,
        outlier,
        evidence,
        quality,
        structure,
        review,
        processed,
        raw_classification,
    ) -> dict:
        folder_url = str(page_data.folder)
        return {
            # top-level identifiers (used by storage summary)
            "status": "success",
            "source_url": url,
            "url_id": url_id,
            "model_version": self.model_loader.version,
            "input_text_hash": input_text_hash,
            "cache_hit": page_data.cache_hit,
            # B1 source
            "source": {
                "source_mode": source_mode,
                "source_url": url,
                "csv_file_path": None,
                "url_column": None,
                "batch_id": batch_id,
                "folder_url": folder_url,
                "raw_html_url": page_data.raw_html_path,
                "parsed_html_url": page_data.parsed_html_path,
                "extracted_json_url": page_data.data_json_path,
                "extracted_text_url": page_data.data_txt_path,
                "input_text_hash": input_text_hash,
                "page_title": page_data.data_json.get("metadata", {}).get("title", ""),
                "extraction_timestamp": page_data.extraction_timestamp,
                "model_version": self.model_loader.version,
            },
            # B2 classification
            "classification": {
                "predicted_category": processed.category,
                "rejected_to_unknown": processed.rejected_to_unknown,
                "rejection_reasons": processed.rejection_reasons,
                "ranked_predictions": [
                    {
                        "rank": rp.rank,
                        "category": rp.category,
                        "confidence_score": rp.confidence_score,
                    }
                    for rp in classification.ranked_predictions
                ],
                "category_scores": classification.category_scores,
                "score_margin": classification.score_margin,
                "multi_category_risk": classification.multi_category_risk,
                "postprocess_flags": processed.flags,
                "postprocess_confidence_zone": processed.confidence_zone,
                "raw_predicted_category": raw_classification.predicted_category,
                "raw_ranked_predictions": [
                    {
                        "rank": rp.rank,
                        "category": rp.category,
                        "confidence_score": rp.confidence_score,
                    }
                    for rp in raw_classification.ranked_predictions
                ],
                "raw_category_scores": raw_classification.category_scores,
                "raw_score_margin": raw_classification.score_margin,
            },
            # B3 evidence
            "evidence": {
                "top_evidence_phrases": evidence.top_evidence_phrases,
                "category_keywords_matched": evidence.category_keywords_matched,
                "dominant_topic_terms": evidence.dominant_topic_terms,
                "heading_signals": evidence.heading_signals,
                "url_signal": evidence.url_signal,
            },
            # B4 content_quality
            "content_quality": {
                "content_length_words": quality.content_length_words,
                "content_length_chars": quality.content_length_chars,
                "extraction_quality": quality.extraction_quality,
                "has_boilerplate_risk": quality.has_boilerplate_risk,
                "language_detected": quality.language_detected,
                "is_primary_language_match": quality.is_primary_language_match,
            },
            # B5 structure
            "structure": {
                "block_type_distribution": structure.block_type_distribution,
                "has_code_blocks": structure.has_code_blocks,
                "has_tables": structure.has_tables,
                "heading_depth": structure.heading_depth,
                "structured_content_ratio": structure.structured_content_ratio,
            },
            # B6 review
            "review": {
                "requires_review": review.requires_review,
                "review_reasons": review.review_reasons,
                "auto_accept": review.auto_accept,
                "outlier_score": review.outlier_score,
            },
        }

    @staticmethod
    def _error_result(
        url: str,
        url_id: str,
        source_mode: str,
        batch_id: Optional[str],
        error: str,
    ) -> dict:
        return {
            "status": "failed",
            "source_url": url,
            "url_id": url_id,
            "source_mode": source_mode,
            "batch_id": batch_id or "",
            "error": error,
        }

    @staticmethod
    def _classification_from_processed(raw, processed, classification_rank: int):
        ordered = sorted(
            processed.all_scores.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_n = min(classification_rank, len(ordered))
        ranked = [
            {
                "rank": i + 1,
                "category": cat,
                "confidence_score": round(float(score), 6),
            }
            for i, (cat, score) in enumerate(ordered[:top_n])
        ]

        from ..core.classifier import RankedPrediction, ClassificationResult

        ranked_predictions = [
            RankedPrediction(
                rank=item["rank"],
                category=item["category"],
                confidence_score=item["confidence_score"],
            )
            for item in ranked
        ]

        return ClassificationResult(
            ranked_predictions=ranked_predictions,
            category_scores={k: float(v) for k, v in processed.all_scores.items()},
            raw_decision_scores=raw.raw_decision_scores,
            score_margin=round(float(processed.score_margin), 6),
            multi_category_risk=raw.multi_category_risk,
            predicted_category=processed.category,
        )
