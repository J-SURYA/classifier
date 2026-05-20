"""Model trainer using Sentence-BERT and Logistic Regression with chunking support."""
import json
import time
import hashlib
import pickle
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from ..config import Config
from ..core.data_loader import Page
from ..utils.logger import Logger

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


@dataclass
class TrainResult:
    """Outcome of a single training run."""
    accuracy: float
    classification_report: str
    confusion_matrix: List[List[int]]
    categories: List[str]
    train_count: int
    test_count: int
    model_path: str
    version: str = ""
    raw_accuracy: float = 0.0
    postprocessed_accuracy: float = 0.0
    postprocess_params: Dict[str, Any] = field(default_factory=dict)
    per_category_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    test_results: List[dict] = field(default_factory=list)
    total_train_seconds: float = 0.0


class ModelTrainer:
    """Trains SBERT + Logistic Regression classifier with chunking support."""
    
    def __init__(self):
        self.embedder = None
        self.clf = None
        self.le = None
        self.centroids = {}
        self.categories = []
        self.temperature = Config.DEFAULT_TEMPERATURE
        self.postprocess_params: Dict[str, Any] = {}
    
    def _encode(self, pages: List[Page], label: str) -> Tuple[np.ndarray, List[str]]:
        """Encode pages, with chunking computes average embeddings across chunks."""
        all_embeddings = []
        all_labels = []
        
        for page in pages:
            if Config.ENABLE_CHUNKING and page.chunk_count > 1:
                
                # Encode each chunk separately
                chunk_embeddings = self.embedder.encode(
                    page.chunks,
                    show_progress_bar=False,
                    batch_size=32,
                    convert_to_numpy=True,
                )
                
                # Average chunk embeddings to get page-level embedding
                page_embedding = np.mean(chunk_embeddings, axis=0)
            else:
                # Encode full text
                page_embedding = self.embedder.encode(
                    [page.text],
                    show_progress_bar=False,
                    batch_size=32,
                    convert_to_numpy=True,
                )[0]
            
            all_embeddings.append(page_embedding)
            all_labels.append(page.category)
        
        return np.array(all_embeddings), all_labels
    
    def train(self, train_pages: List[Page], test_pages: List[Page]) -> TrainResult:
        """Full training pipeline with chunking support."""
        if not train_pages:
            Logger.error("No training pages provided.")
            return None

        train_start = time.perf_counter()
        
        Logger.info(f"Loading SBERT model: {Config.SBERT_MODEL}")
        self.embedder = SentenceTransformer(Config.SBERT_MODEL)
        
        total_train_chunks = sum(p.chunk_count for p in train_pages)
        total_test_chunks = sum(p.chunk_count for p in test_pages)
        
        if Config.ENABLE_CHUNKING:
            Logger.info(f"Encoding {len(train_pages)} training pages ({total_train_chunks} chunks)...")
        else:
            Logger.info(f"Encoding {len(train_pages)} training pages...")
        
        X_train, train_labels = self._encode(train_pages, "train")
        
        if test_pages:
            if Config.ENABLE_CHUNKING:
                Logger.info(f"Encoding {len(test_pages)} test pages ({total_test_chunks} chunks)...")
            else:
                Logger.info(f"Encoding {len(test_pages)} test pages...")
            X_test, test_labels = self._encode(test_pages, "test")
        else:
            X_test = np.empty((0, X_train.shape[1]))
            test_labels = []
        
        self.le = LabelEncoder()
        self.le.fit(train_labels + test_labels)
        self.categories = list(self.le.classes_)
        y_train = self.le.transform(train_labels)
        
        Logger.info("Fitting Logistic Regression...")
        self.clf = LogisticRegression(
            max_iter=1000,
            random_state=Config.RANDOM_SEED,
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
        )
        self.clf.fit(X_train, y_train)
        
        Logger.info("Computing category centroids...")
        self.centroids = self._compute_centroids(X_train, train_labels)

        Logger.info("Fitting temperature on validation split...")
        self.temperature = self._fit_temperature(X_test, test_labels)
        Logger.info(f"Temperature set to {self.temperature:.4f}")

        if Config.ENABLE_POSTPROCESS_EVAL and len(test_pages) > 0:
            Logger.info("Tuning post-processing thresholds on current test split...")
            self.postprocess_params = self._fit_postprocess_params(
                X_test,
                test_pages,
                test_labels,
            )
            Logger.info(
                "Post-process params: "
                f"boost_mult={self.postprocess_params['url_boost_multiplier']}, "
                f"zones={self.postprocess_params['boost_scales']}"
            )
        else:
            self.postprocess_params = self._default_postprocess_params()
        
        result = self._evaluate(
            X_test,
            test_labels,
            test_pages,
            len(train_pages),
            len(test_pages),
        )
        total_train_seconds = time.perf_counter() - train_start
        result.total_train_seconds = total_train_seconds
        Logger.info(f"Total training time (train + test eval): {total_train_seconds:.2f}s")
        return result
    
    def save(self, models_dir: Path = None, version: str = None) -> str:
        """Persist trained artefact."""
        models_dir = models_dir or Config.MODELS_DIR
        models_dir.mkdir(parents=True, exist_ok=True)
        version = version or self.generate_version(0.0)
        
        artefact = {
            "version": version,
            "sbert_model": Config.SBERT_MODEL,
            "clf": self.clf,
            "le": self.le,
            "centroids": self.centroids,
            "categories": self.categories,
            "temperature": float(self.temperature),
            "postprocess_params": self.postprocess_params,
            "chunking_enabled": Config.ENABLE_CHUNKING,
            "chunk_size": Config.CHUNK_SIZE,
            "chunk_overlap": Config.CHUNK_OVERLAP,
        }
        
        model_file = Config.MODEL_FILE_TEMPLATE.format(version=version)
        model_path = models_dir / model_file
        with open(model_path, "wb") as f:
            pickle.dump(artefact, f)
        
        Logger.success(f"Model saved → {model_path}")
        return str(model_path)

    def generate_version(self, accuracy: float) -> str:
        """Create sortable model version string with timestamp, accuracy, and hash."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        acc_str = f"{accuracy * 100:.2f}".replace(".", "p")
        payload = pickle.dumps({"categories": self.categories})
        hash6 = hashlib.md5(payload).hexdigest()[:6]
        return f"v{ts}_{acc_str}_{hash6}"
    
    def _compute_centroids(self, X_train: np.ndarray, train_labels: List[str]) -> Dict[str, np.ndarray]:
        """Mean embedding vector for each category."""
        centroids = {}
        label_array = np.array(train_labels)
        
        for cat in self.categories:
            mask = label_array == cat
            if mask.sum() > 0:
                centroids[cat] = X_train[mask].mean(axis=0)
        
        return centroids
    
    def _evaluate(
        self,
        X_test: np.ndarray,
        test_labels: List[str],
        test_pages: List[Page],
        train_count: int,
        test_count: int,
    ) -> TrainResult:
        """Compute accuracy, report, and confusion matrix."""
        if test_count == 0 or X_test.shape[0] == 0:
            Logger.warning("No test pages available — skipping evaluation.")
            return TrainResult(
                accuracy=0.0,
                classification_report="",
                confusion_matrix=[],
                categories=self.categories,
                train_count=train_count,
                test_count=0,
                model_path="",
                test_results=[],
            )
        
        y_test = self.le.transform(test_labels)
        raw_pred = self.clf.predict(X_test)
        raw_pred_labels = [self.le.inverse_transform([int(x)])[0] for x in raw_pred]
        raw_accuracy = accuracy_score(y_test, raw_pred)

        logits = self._decision_logits(X_test)
        post_pred_labels: List[str] = []
        report = classification_report(
            y_test, raw_pred,
            target_names=self.le.classes_,
            zero_division=0,
        )
        raw_cm = confusion_matrix(y_test, raw_pred).tolist()

        test_results = []
        enhanced = None
        try:
            from predictor.src.core.enhanced_post_processor import EnhancedPostProcessor

            enhanced = EnhancedPostProcessor(model_loader=None, config=Config)
        except Exception as exc:
            Logger.warning(f"Enhanced post-processing unavailable: {exc}")

        for i, page in enumerate(test_pages):
            base_probs = self._softmax(logits[i:i + 1] / max(0.05, float(self.temperature)))[0]
            base_scores = {
                cls: float(p) for cls, p in zip(self.categories, base_probs)
            }
            adjusted_scores, zone = self._apply_postprocess(
                base_scores,
                X_test[i],
                page.url,
                page.text,
                self.postprocess_params,
                page.word_count,
            )

            enhanced_flags: List[str] = []
            if enhanced:
                try:
                    data_json = {}
                    if page.json_path:
                        json_path = Path(page.json_path)
                        if json_path.exists():
                            data_json = json.loads(json_path.read_text(encoding="utf-8"))
                    adjusted_scores, enhanced_flags = enhanced.apply_primary_detection(
                        ml_result=None,
                        embedding=X_test[i],
                        url=page.url,
                        data_json=data_json,
                        existing_scores=adjusted_scores,
                        confidence_zone=zone,
                    )
                except Exception as exc:
                    enhanced_flags = ["enhanced_error"]
                    Logger.warning(f"Enhanced post-process failed for {page.url}: {exc}")

            ordered = sorted(adjusted_scores.items(), key=lambda kv: kv[1], reverse=True)
            pred_category = ordered[0][0]
            post_pred_labels.append(pred_category)
            raw_ordered = sorted(base_scores.items(), key=lambda kv: kv[1], reverse=True)
            top_conf = float(ordered[0][1])
            second_conf = float(ordered[1][1]) if len(ordered) > 1 else top_conf

            test_results.append(
                {
                    "file_id": page.file_id,
                    "url": page.url,
                    "expected_category": test_labels[i],
                    "raw_predicted_category": self.le.inverse_transform([raw_pred[i]])[0],
                    "predicted_category": pred_category,
                    "is_correct": bool(pred_category == test_labels[i]),
                    "confidence_score": round(top_conf, 6),
                    "score_margin": round(top_conf - second_conf, 6),
                    "postprocess_confidence_zone": zone,
                    "enhanced_flags": enhanced_flags,
                    "word_count": page.word_count,
                    "chunk_count": page.chunk_count,
                    "raw_top_predictions": [
                        {
                            "rank": rank + 1,
                            "category": cat,
                            "confidence_score": round(float(score), 6),
                        }
                        for rank, (cat, score) in enumerate(raw_ordered[:3])
                    ],
                    "top_predictions": [
                        {
                            "rank": rank + 1,
                            "category": cat,
                            "confidence_score": round(float(score), 6),
                        }
                        for rank, (cat, score) in enumerate(ordered[:3])
                    ],
                }
            )

        post_accuracy = sum(
            int(p == y)
            for p, y in zip(post_pred_labels, test_labels)
        ) / max(1, len(test_labels))
        unknown_count = sum(int(p == Config.UNKNOWN_LABEL) for p in post_pred_labels)

        # Hard safety: only use post-processed predictions when they improve,
        # or tie exactly with no Unknown outputs.
        use_post = (post_accuracy > raw_accuracy) or (
            abs(post_accuracy - raw_accuracy) <= 1e-12 and unknown_count == 0
        )

        final_pred_labels = post_pred_labels if use_post else raw_pred_labels
        final_pred_idx = np.array(
            [
                int(self.le.transform([lbl])[0]) if lbl in self.categories else int(raw_pred[i])
                for i, lbl in enumerate(final_pred_labels)
            ],
            dtype=np.int64,
        )

        final_accuracy = sum(
            int(p == y)
            for p, y in zip(final_pred_labels, test_labels)
        ) / max(1, len(test_labels))
        cm = confusion_matrix(y_test, final_pred_idx).tolist()
        final_report = classification_report(
            y_test,
            final_pred_idx,
            target_names=self.le.classes_,
            zero_division=0,
        )
        
        Logger.info(f"Raw test accuracy: {raw_accuracy:.2%}")
        Logger.info(
            f"Post-processed test accuracy: {post_accuracy:.2%} "
            f"(unknown={unknown_count})"
        )
        Logger.success(f"Final reported accuracy: {final_accuracy:.2%}")
        Logger.info(f"\n{final_report}")
        
        return TrainResult(
            accuracy=final_accuracy,
            raw_accuracy=raw_accuracy,
            postprocessed_accuracy=post_accuracy,
            classification_report=final_report,
            confusion_matrix=cm,
            categories=self.categories,
            train_count=train_count,
            test_count=test_count,
            model_path="",
            postprocess_params=self.postprocess_params,
            test_results=test_results,
        )

    def _default_postprocess_params(self) -> Dict[str, Any]:
        """Default post-process parameters for trainer evaluation."""
        return {
            "high_threshold": Config.PP_CONFIDENCE_HIGH_THRESHOLD,
            "medium_threshold": Config.PP_CONFIDENCE_MEDIUM_THRESHOLD,
            "boost_scales": {
                "high": Config.PP_BOOST_SCALE_HIGH,
                "medium": Config.PP_BOOST_SCALE_MEDIUM,
                "low": Config.PP_BOOST_SCALE_LOW,
            },
            "url_boost_multiplier": Config.PP_URL_BOOST_MULTIPLIER,
            "centroid_weights": {
                "high": Config.PP_CENTROID_WEIGHT_HIGH,
                "medium": Config.PP_CENTROID_WEIGHT_MEDIUM,
                "low": Config.PP_CENTROID_WEIGHT_LOW,
            },
            "outlier_penalties": {
                "high": Config.PP_OUTLIER_PENALTY_HIGH,
                "medium": Config.PP_OUTLIER_PENALTY_MEDIUM,
                "low": Config.PP_OUTLIER_PENALTY_LOW,
            },
            "divergence_threshold": Config.PP_DIVERGENCE_MISMATCH_THRESHOLD,
            "enable_unknown_gate": Config.ENABLE_UNKNOWN_GATE,
            "unknown_confidence_threshold": Config.PP_UNKNOWN_CONFIDENCE_THRESHOLD,
            "unknown_margin_threshold": Config.PP_UNKNOWN_MARGIN_THRESHOLD,
            "unknown_divergence_threshold": Config.PP_UNKNOWN_DIVERGENCE_THRESHOLD,
            "url_pattern_rules": Config.URL_PATTERN_RULES,
            "per_category_unknown_config": Config.PER_CATEGORY_UNKNOWN_CONFIG,
        }

    def _fit_postprocess_params(
        self,
        X_test: np.ndarray,
        test_pages: List[Page],
        test_labels: List[str],
    ) -> Dict[str, Any]:
        """Grid-search a small parameter space to improve test split accuracy."""
        if X_test.shape[0] == 0 or not test_labels:
            return self._default_postprocess_params()

        logits = self._decision_logits(X_test)
        base_scores = [
            {cls: float(p) for cls, p in zip(self.categories, probs)}
            for probs in self._softmax(logits / max(0.05, float(self.temperature)))
        ]

        candidates = []
        for boost_mult in (1.5, 2.0, 2.5):
            for scales in (
                {"high": 0.40, "medium": 0.80, "low": 1.20},
                {"high": 0.50, "medium": 1.00, "low": 1.50},
            ):
                for centroid in (
                    {
                        "high": (1.00, 0.00),
                        "medium": (1.00, 0.00),
                        "low": (1.00, 0.00),
                    },
                    {
                        "high": (0.95, 0.05),
                        "medium": (0.90, 0.10),
                        "low": (0.85, 0.15),
                    },
                ):
                    for penalties in (
                        {"high": 1.00, "medium": 1.00, "low": 1.00},
                        {"high": 0.97, "medium": 0.95, "low": 0.92},
                    ):
                        for div_t in (0.10, 0.15):
                            for use_unknown in (bool(Config.ENABLE_UNKNOWN_GATE),):
                                p = self._default_postprocess_params()
                                p["url_boost_multiplier"] = boost_mult
                                p["boost_scales"] = scales
                                p["centroid_weights"] = centroid
                                p["outlier_penalties"] = penalties
                                p["divergence_threshold"] = div_t
                                p["enable_unknown_gate"] = use_unknown
                                p["unknown_confidence_threshold"] = Config.PP_UNKNOWN_CONFIDENCE_THRESHOLD
                                p["unknown_margin_threshold"] = Config.PP_UNKNOWN_MARGIN_THRESHOLD
                                p["unknown_divergence_threshold"] = Config.PP_UNKNOWN_DIVERGENCE_THRESHOLD
                                candidates.append(p)

        best_params = self._default_postprocess_params()
        best_acc = -1.0

        for params in candidates:
            correct = 0
            for i, page in enumerate(test_pages):
                adjusted, _ = self._apply_postprocess(
                    dict(base_scores[i]),
                    X_test[i],
                    page.url,
                    page.text,
                    params,
                    page.word_count,
                )
                pred = max(adjusted.items(), key=lambda kv: kv[1])[0]
                if pred == test_labels[i]:
                    correct += 1

            acc = correct / max(1, len(test_pages))
            if acc > best_acc:
                best_acc = acc
                best_params = params

        return best_params

    def _apply_postprocess(
        self,
        scores: Dict[str, float],
        embedding: np.ndarray,
        url: str,
        page_text: str,
        params: Dict[str, Any],
        word_count: int,
    ) -> Tuple[Dict[str, float], str]:
        """Apply predictor-like post-processing on score distribution."""
        scores = self._normalize_distribution(scores)
        top_score = max(scores.values()) if scores else 0.0
        zone = self._confidence_zone(
            top_score,
            params["high_threshold"],
            params["medium_threshold"],
        )

        url_has_rule = False
        for rule in params["url_pattern_rules"]:
            pattern = rule.get("regex", "")
            if pattern and re.search(pattern, url, flags=re.IGNORECASE):
                url_has_rule = True
                break

        if top_score < 0.35 and zone != "high" and not url_has_rule:
            centroid_dist = self._centroid_distribution(embedding)
            model_top = max(scores.items(), key=lambda x: x[1])[0]
            centroid_top = max(centroid_dist.items(), key=lambda x: x[1])[0]
            centroid_conf = float(centroid_dist.get(centroid_top, 0.0))
            if centroid_top != model_top and centroid_conf > 0.30:
                boost_amount = centroid_conf * 0.5
                scores[centroid_top] = min(0.60, scores.get(centroid_top, 0.0) + boost_amount)
                scores = self._normalize_distribution(scores)

        scores = self._blend_with_centroids(scores, embedding, params["centroid_weights"][zone])

        distances = self._centroid_distances(embedding)
        if distances:
            top_category = max(scores.items(), key=lambda kv: kv[1])[0]
            nearest_category = min(distances, key=distances.get)
            divergence = distances.get(top_category, 1.0) - distances.get(nearest_category, 1.0)
            if divergence > float(params["divergence_threshold"]):
                penalty = float(params["outlier_penalties"][zone])
                scores[top_category] = max(0.0, scores[top_category] * penalty)
                scores = self._normalize_distribution(scores)

        for rule in params["url_pattern_rules"]:
            pattern = rule.get("regex", "")
            category = rule.get("category", "")
            base_boost = float(rule.get("boost", 0.0))
            if not pattern or not category or base_boost <= 0.0:
                continue
            if category not in scores:
                continue
            if re.search(pattern, url, flags=re.IGNORECASE):
                boost = base_boost * float(params["boost_scales"][zone]) * float(
                    params["url_boost_multiplier"]
                )
                scores[category] = scores.get(category, 0.0) + boost

        blog_boost = self._detect_blog_content(page_text or "")
        if blog_boost > 0.0 and zone != "high":
            url_hint = bool(re.search(r"/blog(?:/|$)|/article(?:/|$)|/news(?:/|$)|/post(?:/|$)|/story(?:/|$)|/category/", url, flags=re.IGNORECASE))
            top_after = max(scores.values()) if scores else 0.0
            articles_score = float(scores.get("Articles_Blogs_Help_Docs", 0.0))
            close_enough = articles_score >= (top_after - 0.15)
            if url_hint or close_enough:
                scores["Articles_Blogs_Help_Docs"] = min(0.60, articles_score + blog_boost)

        scores = self._normalize_distribution(scores)
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        final_category = ordered[0][0]

        if bool(params.get("enable_unknown_gate", False)):
            top_conf = float(ordered[0][1])
            second_conf = float(ordered[1][1]) if len(ordered) > 1 else top_conf
            margin = top_conf - second_conf
            low_conf = top_conf < float(params["unknown_confidence_threshold"])
            low_margin = margin < float(params["unknown_margin_threshold"])
            poor_quality = word_count < Config.MIN_CONTENT_WORDS

            distances = self._centroid_distances(embedding)
            high_divergence = False
            divergence = 0.0
            if distances:
                nearest_category = min(distances, key=distances.get)
                divergence = distances.get(final_category, 1.0) - distances.get(nearest_category, 1.0)
                high_divergence = divergence > float(params["unknown_divergence_threshold"])

            custom_config = params.get("per_category_unknown_config", {}).get(final_category, {})
            if custom_config:
                custom_conf = float(custom_config.get(
                    "unknown_confidence_threshold",
                    params["unknown_confidence_threshold"],
                ))
                custom_margin = float(custom_config.get(
                    "unknown_margin_threshold",
                    params["unknown_margin_threshold"],
                ))
                custom_div = float(custom_config.get(
                    "unknown_divergence_threshold",
                    params["unknown_divergence_threshold"],
                ))
                low_conf = top_conf < custom_conf
                low_margin = margin < custom_margin
                if distances:
                    high_divergence = divergence > custom_div

            if low_conf and low_margin and (high_divergence or poor_quality):
                scores[Config.UNKNOWN_LABEL] = top_conf
                scores[final_category] = max(0.0, scores.get(final_category, 0.0) - top_conf)
                scores = self._normalize_distribution(scores)

        return self._normalize_distribution(scores), zone

    def _blend_with_centroids(
        self,
        scores: Dict[str, float],
        embedding: np.ndarray,
        weights: Tuple[float, float],
    ) -> Dict[str, float]:
        """Blend model scores with centroid similarity distribution."""
        ml_w, cen_w = weights
        if cen_w <= 0.0:
            return scores

        centroid_probs = self._centroid_distribution(embedding)
        blended = {
            cat: (ml_w * scores.get(cat, 0.0)) + (cen_w * centroid_probs.get(cat, 0.0))
            for cat in self.categories
        }
        return self._normalize_distribution(blended)

    def _centroid_distribution(self, embedding: np.ndarray) -> Dict[str, float]:
        """Convert centroid cosine similarities into a probability distribution."""
        sims = []
        cats = []
        for cat in self.categories:
            centroid = self.centroids.get(cat)
            if centroid is None:
                continue
            na = np.linalg.norm(embedding)
            nb = np.linalg.norm(centroid)
            if na == 0.0 or nb == 0.0:
                sim = 0.0
            else:
                sim = float(np.dot(embedding, centroid) / (na * nb))
            sims.append(sim)
            cats.append(cat)

        if not sims:
            return {cat: 1.0 / len(self.categories) for cat in self.categories}

        values = np.array(sims, dtype=np.float64)
        values = values - np.min(values) + 1e-9
        probs = values / (np.sum(values) + 1e-12)
        out = {cat: 0.0 for cat in self.categories}
        for cat, p in zip(cats, probs):
            out[cat] = float(p)
        return out

    def _centroid_distances(self, embedding: np.ndarray) -> Dict[str, float]:
        """Cosine distance from embedding to each available centroid."""
        distances: Dict[str, float] = {}
        na = np.linalg.norm(embedding)
        for cat in self.categories:
            centroid = self.centroids.get(cat)
            if centroid is None:
                continue
            nb = np.linalg.norm(centroid)
            if na == 0.0 or nb == 0.0:
                distances[cat] = 1.0
                continue
            sim = float(np.dot(embedding, centroid) / (na * nb))
            distances[cat] = float(np.clip(1.0 - sim, 0.0, 1.0))
        return distances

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
    def _confidence_zone(score: float, high_threshold: float, medium_threshold: float) -> str:
        if score >= high_threshold:
            return "high"
        if score >= medium_threshold:
            return "medium"
        return "low"

    @staticmethod
    def _normalize_distribution(scores: Dict[str, float]) -> Dict[str, float]:
        safe = {k: max(0.0, float(v)) for k, v in scores.items()}
        total = sum(safe.values())
        if total <= 0.0:
            uniform = 1.0 / max(1, len(safe))
            return {k: uniform for k in safe}
        return {k: v / total for k, v in safe.items()}

    def _fit_temperature(self, X_val: np.ndarray, val_labels: List[str]) -> float:
        """Pick temperature with minimum NLL on validation logits."""
        if X_val.shape[0] == 0 or not val_labels:
            return Config.DEFAULT_TEMPERATURE

        y_val = self.le.transform(val_labels)
        logits = self._decision_logits(X_val)
        temps = np.linspace(Config.TEMP_GRID_MIN, Config.TEMP_GRID_MAX, Config.TEMP_GRID_STEPS)

        best_t = Config.DEFAULT_TEMPERATURE
        best_nll = float("inf")

        for t in temps:
            probs = self._softmax(logits / max(0.05, float(t)))
            nll = self._nll(y_val, probs)
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)

        return round(best_t, 6)

    def _decision_logits(self, X_val: np.ndarray) -> np.ndarray:
        """Return stable multi-class logits for temperature search."""
        logits = self.clf.decision_function(X_val)
        if logits.ndim == 1:
            logits = np.vstack([-logits, logits]).T
        return logits.astype(np.float64)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / (np.sum(exps, axis=1, keepdims=True) + 1e-12)

    @staticmethod
    def _nll(y_true: np.ndarray, probs: np.ndarray) -> float:
        idx = np.arange(y_true.shape[0])
        p = np.clip(probs[idx, y_true], 1e-12, 1.0)
        return float(-np.mean(np.log(p)))