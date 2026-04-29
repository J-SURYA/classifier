"""Deterministic six-level post-processing for prediction refinement."""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from ..config import Config
from ..core.classifier import ClassificationResult, RankedPrediction
from ..core.model_loader import ModelLoader


@dataclass
class ProcessedResult:
    category: str
    confidence: float
    all_scores: Dict[str, float]
    ranked_predictions: List[RankedPrediction]
    score_margin: float
    flags: List[str] = field(default_factory=list)
    divergence: float = 0.0
    predicted_distance: float = -1.0
    nearest_category: str = ""
    nearest_distance: float = -1.0
    confidence_zone: str = "low"
    rejected_to_unknown: bool = False
    rejection_reasons: List[str] = field(default_factory=list)


class PostProcessor:
    """Applies confidence-aware, deterministic score refinements in strict order."""

    def __init__(self, model_loader: ModelLoader, config=Config):
        self.model_loader = model_loader
        self.config = config
        self.params = self.model_loader.postprocess_params or {}
        self.params["enable_unknown_gate"] = bool(self.config.ENABLE_UNKNOWN_GATE)
        self.params.setdefault(
            "unknown_confidence_threshold",
            self.config.PP_UNKNOWN_CONFIDENCE_THRESHOLD,
        )
        self.params.setdefault(
            "unknown_margin_threshold",
            self.config.PP_UNKNOWN_MARGIN_THRESHOLD,
        )
        self.params.setdefault(
            "unknown_divergence_threshold",
            self.config.PP_UNKNOWN_DIVERGENCE_THRESHOLD,
        )
        self.params.setdefault(
            "per_category_unknown_config",
            self.config.PER_CATEGORY_UNKNOWN_CONFIG,
        )

    def process(
        self,
        ml_result: ClassificationResult,
        embedding: np.ndarray,
        page_text: str,
        url: str,
        structured_content: List[dict],
        extraction_quality: str,
    ) -> ProcessedResult:
        (
            scores,
            zone,
            divergence,
            predicted_distance,
            nearest_category,
            nearest_distance,
            flags,
            rejected,
            rejection_reasons,
        ) = self._apply_postprocess(
            ml_result,
            embedding,
            url,
            page_text,
        )
        ranked = self._build_ranked(scores)
        final_category = ranked[0].category if ranked else ""
        if rejected:
            flags.append("unknown_rejected")

        return ProcessedResult(
            category=final_category,
            confidence=ranked[0].confidence_score,
            all_scores=scores,
            ranked_predictions=ranked,
            score_margin=self._score_margin(ranked),
            flags=flags,
            divergence=divergence,
            predicted_distance=predicted_distance,
            nearest_category=nearest_category,
            nearest_distance=nearest_distance,
            confidence_zone=zone,
            rejected_to_unknown=rejected,
            rejection_reasons=rejection_reasons,
        )

    def _apply_postprocess(
        self,
        ml_result: ClassificationResult,
        embedding: np.ndarray,
        url: str,
        page_text: str,
    ) -> Tuple[
        Dict[str, float],
        str,
        float,
        float,
        str,
        float,
        List[str],
        bool,
        List[str],
    ]:
        """Apply trainer-like post-processing and return score distribution + metadata."""
        classes = list(self.model_loader.le.classes_)

        # Level 1: confidence calibration
        scores = self._calibrate_scores(ml_result, classes)
        ranked = self._build_ranked(scores)

        # Level 2: centroid re-ranking
        zone = self._confidence_zone(ranked[0].confidence_score)

        rules = self._param("url_pattern_rules", self.config.URL_PATTERN_RULES)
        url_has_rule = self._url_matches_any_rule(url, rules)
        if ranked[0].confidence_score < 0.35 and zone != "high" and not url_has_rule:
            centroid_dist = self._centroid_distribution(embedding, classes)
            model_top = max(scores.items(), key=lambda x: x[1])[0]
            centroid_top = max(centroid_dist.items(), key=lambda x: x[1])[0]
            centroid_conf = float(centroid_dist.get(centroid_top, 0.0))
            if centroid_top != model_top and centroid_conf > 0.30:
                boost_amount = centroid_conf * 0.5
                scores[centroid_top] = min(0.60, scores.get(centroid_top, 0.0) + boost_amount)
                scores = self._normalize_distribution(scores)

        scores = self._blend_with_centroids(scores, embedding, classes, zone)

        # Level 3: outlier penalization
        (
            scores,
            divergence,
            predicted_distance,
            nearest_category,
            nearest_distance,
            outlier_flags,
        ) = self._penalize_outlier(scores, embedding, classes, zone)

        # Level 4: URL pattern boost
        scores, url_flags = self._apply_url_boost(scores, url, zone)

        # Level 5: blog content signal boost (guarded)
        scores = self._apply_blog_content_boost(scores, page_text, url, zone)

        # Level 5/6: Unknown gate (score adjustment)
        scores, rejected, rejection_reasons = self._apply_unknown_gate(
            scores,
            divergence,
            page_text,
        )

        flags = outlier_flags + url_flags
        return (
            scores,
            zone,
            divergence,
            predicted_distance,
            nearest_category,
            nearest_distance,
            flags,
            rejected,
            rejection_reasons,
        )

    def _calibrate_scores(
        self,
        ml_result: ClassificationResult,
        classes: List[str],
    ) -> Dict[str, float]:
        logits = np.array(
            [ml_result.raw_decision_scores.get(cls, -1e9) for cls in classes],
            dtype=np.float64,
        )
        temperature = max(0.05, float(self.model_loader.temperature))
        scaled = logits / temperature
        probs = self._softmax(scaled)
        return {cls: float(p) for cls, p in zip(classes, probs)}

    def _blend_with_centroids(
        self,
        ml_scores: Dict[str, float],
        embedding: np.ndarray,
        classes: List[str],
        zone: str,
    ) -> Dict[str, float]:
        centroid_probs = self._centroid_distribution(embedding, classes)
        ml_w, cen_w = self._centroid_weights(zone)

        blended = {
            cls: (ml_w * ml_scores.get(cls, 0.0)) + (cen_w * centroid_probs.get(cls, 0.0))
            for cls in classes
        }
        return self._normalize_distribution(blended)

    def _penalize_outlier(
        self,
        scores: Dict[str, float],
        embedding: np.ndarray,
        classes: List[str],
        zone: str,
    ) -> Tuple[Dict[str, float], float, float, str, float, List[str]]:
        distances = self._centroid_distances(embedding, classes)
        top_category = max(scores, key=scores.get)
        predicted_distance = distances.get(top_category, -1.0)

        if not distances or predicted_distance < 0.0:
            return scores, 0.0, -1.0, "", -1.0, ["unknown_outlier"]

        nearest_category = min(distances, key=distances.get)
        nearest_distance = distances[nearest_category]
        divergence = round(predicted_distance - nearest_distance, 6)

        flags: List[str] = []
        threshold = float(
            self._param("divergence_threshold", self.config.PP_DIVERGENCE_MISMATCH_THRESHOLD)
        )
        if divergence > threshold:
            flags.append("possible_mismatch")
            penalty = self._outlier_penalty(zone)
            adjusted = dict(scores)
            adjusted[top_category] = max(0.0, adjusted[top_category] * penalty)
            adjusted = self._normalize_distribution(adjusted)
        else:
            adjusted = scores

        return (
            adjusted,
            divergence,
            round(predicted_distance, 6),
            nearest_category,
            round(nearest_distance, 6),
            flags,
        )

    def _apply_url_boost(
        self,
        scores: Dict[str, float],
        url: str,
        zone: str,
    ) -> Tuple[Dict[str, float], List[str]]:
        adjusted = dict(scores)
        flags: List[str] = []
        multiplier = self._boost_multiplier(zone)

        rules = self._param("url_pattern_rules", self.config.URL_PATTERN_RULES)
        for rule in rules:
            pattern = rule.get("regex", "")
            category = self._match_category(rule.get("category", ""), adjusted.keys())
            base_boost = float(rule.get("boost", 0.0))

            if not pattern or not category or base_boost <= 0.0:
                continue
            if re.search(pattern, url, flags=re.IGNORECASE):
                adjusted[category] = adjusted.get(category, 0.0) + (
                    base_boost * multiplier * self._url_boost_multiplier()
                )
                flags.append(f"url_boost:{category}")

        return self._normalize_distribution(adjusted), flags

    @staticmethod
    def _softmax(values: np.ndarray) -> np.ndarray:
        shifted = values - np.max(values)
        exps = np.exp(shifted)
        return exps / (np.sum(exps) + 1e-12)

    @staticmethod
    def _normalize_distribution(scores: Dict[str, float]) -> Dict[str, float]:
        safe = {k: max(0.0, float(v)) for k, v in scores.items()}
        total = sum(safe.values())
        if total <= 0.0:
            uniform = 1.0 / max(1, len(safe))
            return {k: uniform for k in safe}
        return {k: v / total for k, v in safe.items()}

    @staticmethod
    def _build_ranked(scores: Dict[str, float]) -> List[RankedPrediction]:
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [
            RankedPrediction(rank=i + 1, category=cat, confidence_score=round(float(score), 6))
            for i, (cat, score) in enumerate(ordered)
        ]

    @staticmethod
    def _score_margin(ranked: List[RankedPrediction]) -> float:
        if not ranked:
            return 0.0
        if len(ranked) == 1:
            return round(ranked[0].confidence_score, 6)
        return round(ranked[0].confidence_score - ranked[1].confidence_score, 6)

    def _confidence_zone(self, top_score: float) -> str:
        if top_score >= self._param("high_threshold", self.config.PP_CONFIDENCE_HIGH_THRESHOLD):
            return "high"
        if top_score >= self._param("medium_threshold", self.config.PP_CONFIDENCE_MEDIUM_THRESHOLD):
            return "medium"
        return "low"

    def _centroid_weights(self, zone: str) -> Tuple[float, float]:
        centroid = self._param("centroid_weights", {})
        fallback = {
            "high": self.config.PP_CENTROID_WEIGHT_HIGH,
            "medium": self.config.PP_CENTROID_WEIGHT_MEDIUM,
            "low": self.config.PP_CENTROID_WEIGHT_LOW,
        }
        raw = centroid.get(zone, fallback[zone])
        return float(raw[0]), float(raw[1])

    def _outlier_penalty(self, zone: str) -> float:
        penalties = self._param("outlier_penalties", {})
        fallback = {
            "high": self.config.PP_OUTLIER_PENALTY_HIGH,
            "medium": self.config.PP_OUTLIER_PENALTY_MEDIUM,
            "low": self.config.PP_OUTLIER_PENALTY_LOW,
        }
        return float(penalties.get(zone, fallback[zone]))

    def _boost_multiplier(self, zone: str) -> float:
        scales = self._param("boost_scales", {})
        fallback = {
            "high": self.config.PP_BOOST_SCALE_HIGH,
            "medium": self.config.PP_BOOST_SCALE_MEDIUM,
            "low": self.config.PP_BOOST_SCALE_LOW,
        }
        return float(scales.get(zone, fallback[zone]))

    def _url_boost_multiplier(self) -> float:
        return float(
            self._param("url_boost_multiplier", self.config.PP_URL_BOOST_MULTIPLIER)
        )

    def _apply_unknown_gate(
        self,
        scores: Dict[str, float],
        divergence: float,
        page_text: str,
    ) -> Tuple[Dict[str, float], bool, List[str]]:
        """Conservative Unknown gate that mirrors trainer post-processing."""
        enabled = bool(self._param("enable_unknown_gate", self.config.ENABLE_UNKNOWN_GATE))
        if not scores or not enabled:
            return scores, False, []

        ranked = self._build_ranked(scores)
        top_conf = ranked[0].confidence_score
        margin = self._score_margin(ranked)
        reasons: List[str] = []

        conf_th = float(
            self._param(
                "unknown_confidence_threshold",
                self.config.PP_UNKNOWN_CONFIDENCE_THRESHOLD,
            )
        )
        margin_th = float(
            self._param(
                "unknown_margin_threshold",
                self.config.PP_UNKNOWN_MARGIN_THRESHOLD,
            )
        )
        div_th = float(
            self._param(
                "unknown_divergence_threshold",
                self.config.PP_UNKNOWN_DIVERGENCE_THRESHOLD,
            )
        )

        final_category = ranked[0].category
        custom = self._param("per_category_unknown_config", {}).get(final_category, {})
        if custom:
            conf_th = float(custom.get("unknown_confidence_threshold", conf_th))
            margin_th = float(custom.get("unknown_margin_threshold", margin_th))
            div_th = float(custom.get("unknown_divergence_threshold", div_th))

        low_conf = top_conf < conf_th
        low_margin = margin < margin_th
        high_divergence = divergence > div_th
        poor_quality = len(page_text.split()) < self.config.MIN_CONTENT_WORDS

        if low_conf:
            reasons.append("low_confidence")
        if low_margin:
            reasons.append("ambiguous")
        if high_divergence:
            reasons.append("high_divergence")
        if poor_quality:
            reasons.append("poor_extraction")

        # Strict condition to minimize impact on existing accuracy.
        reject = low_conf and low_margin and (high_divergence or poor_quality)
        if reject:
            adjusted = dict(scores)
            adjusted[self.config.UNKNOWN_LABEL] = top_conf
            top_cat = ranked[0].category
            adjusted[top_cat] = max(0.0, adjusted.get(top_cat, 0.0) - top_conf)
            adjusted = self._normalize_distribution(adjusted)
            return adjusted, True, reasons

        return scores, False, []

    def _apply_blog_content_boost(
        self,
        scores: Dict[str, float],
        page_text: str,
        url: str,
        zone: str,
    ) -> Dict[str, float]:
        blog_boost = self._detect_blog_content(page_text or "")
        if blog_boost <= 0.0 or zone == "high":
            return scores

        articles_cat = self._match_category("Articles_Blogs_Help_Docs", scores.keys())
        if not articles_cat:
            return scores

        url_hint = bool(
            re.search(
                r"/blog(?:/|$)|/article(?:/|$)|/news(?:/|$)|/post(?:/|$)|/story(?:/|$)|/category/",
                url,
                flags=re.IGNORECASE,
            )
        )
        top_after = max(scores.values()) if scores else 0.0
        articles_score = float(scores.get(articles_cat, 0.0))
        close_enough = articles_score >= (top_after - 0.15)

        if url_hint or close_enough:
            adjusted = dict(scores)
            adjusted[articles_cat] = min(0.60, articles_score + blog_boost)
            return self._normalize_distribution(adjusted)

        return scores

    def _param(self, key: str, default):
        return self.params.get(key, default)

    @staticmethod
    def _detect_blog_content(text: str) -> float:
        """Return a capped boost score indicating blog/article-style content."""
        if not text:
            return 0.0

        blog_signals = [
            "opinion",
            "believe",
            "think that",
            "according to",
            "however",
            "furthermore",
            "consequently",
            "firstly",
            "secondly",
            "finally",
            "in conclusion",
            "this article",
            "as we saw",
            "previously",
        ]

        text_lower = text.lower()[:5000]
        score = sum(1 for signal in blog_signals if signal in text_lower)
        return min(0.3, score / 30)

    @staticmethod
    def _url_matches_any_rule(url: str, rules: List[dict]) -> bool:
        for rule in rules:
            pattern = rule.get("regex", "")
            if pattern and re.search(pattern, url, flags=re.IGNORECASE):
                return True
        return False

    def _centroid_distribution(
        self,
        embedding: np.ndarray,
        classes: List[str],
    ) -> Dict[str, float]:
        sims = {}
        for cls in classes:
            centroid = self.model_loader.centroids.get(cls)
            if centroid is None:
                sims[cls] = 0.0
            else:
                sims[cls] = self._cosine_similarity(embedding, centroid)

        values = np.array([sims[c] for c in classes], dtype=np.float64)
        min_v = float(values.min())
        shifted = values - min_v + 1e-9
        probs = shifted / (shifted.sum() + 1e-12)
        return {cls: float(p) for cls, p in zip(classes, probs)}

    def _centroid_distances(
        self,
        embedding: np.ndarray,
        classes: List[str],
    ) -> Dict[str, float]:
        distances: Dict[str, float] = {}
        for cls in classes:
            centroid = self.model_loader.centroids.get(cls)
            if centroid is None:
                continue
            distances[cls] = self._cosine_distance(embedding, centroid)
        return distances

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    @staticmethod
    def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        sim = PostProcessor._cosine_similarity(a, b)
        return float(np.clip(1.0 - sim, 0.0, 1.0))

    @staticmethod
    def _match_category(alias: str, categories) -> str:
        if not alias:
            return ""

        target = alias.lower().replace("_", " ")
        exact = None

        for cat in categories:
            norm = cat.lower().replace("_", " ")
            if norm == target:
                exact = cat
                break
        if exact:
            return exact

        for cat in categories:
            norm = cat.lower().replace("_", " ")
            if target in norm or norm in target:
                return cat

        return ""
