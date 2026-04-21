"""Classifier — wraps LR predict_proba and decision_function."""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from ..config import Config
from ..core.model_loader import ModelLoader


@dataclass
class RankedPrediction:
    rank: int
    category: str
    confidence_score: float


@dataclass
class ClassificationResult:
    ranked_predictions: List[RankedPrediction]
    category_scores: Dict[str, float]  # softmax probabilities
    raw_decision_scores: Dict[str, float]  # pre-softmax LR scores (for evidence)
    score_margin: float
    multi_category_risk: bool
    predicted_category: str  # top-1 shortcut


def classify(embedding: np.ndarray, model_loader: ModelLoader, classification_rank: int) -> ClassificationResult:
    """Run LR inference and return a fully populated ClassificationResult."""
    vec = embedding.reshape(1, -1)

    # Softmax probabilities
    proba = model_loader.clf.predict_proba(vec)[0]
    # Pre-softmax decision scores (raw LR activation per category)
    raw_scores = model_loader.clf.decision_function(vec)[0]

    classes = model_loader.le.classes_

    category_scores = {cls: float(p) for cls, p in zip(classes, proba)}
    raw_decision_scores = {cls: float(r) for cls, r in zip(classes, raw_scores)}

    # Sort descending by probability
    sorted_items = sorted(category_scores.items(), key=lambda kv: kv[1], reverse=True)

    top_n = min(classification_rank, len(sorted_items))
    ranked_predictions = [
        RankedPrediction(rank=i + 1, category=cat, confidence_score=round(score, 6))
        for i, (cat, score) in enumerate(sorted_items[:top_n])
    ]

    # Score margin: rank-1 minus rank-2 (0.0 when only one category)
    score_margin = (
        sorted_items[0][1] - sorted_items[1][1]
        if len(sorted_items) >= 2
        else sorted_items[0][1]
    )

    # Multi-category risk: ≥2 categories exceed threshold
    multi_category_risk = (
        sum(
            1 for s in category_scores.values()
            if s > Config.MULTI_CATEGORY_RISK_THRESHOLD
        )
        >= 2
    )

    return ClassificationResult(
        ranked_predictions=ranked_predictions,
        category_scores=category_scores,
        raw_decision_scores=raw_decision_scores,
        score_margin=round(score_margin, 6),
        multi_category_risk=multi_category_risk,
        predicted_category=ranked_predictions[0].category,
    )
