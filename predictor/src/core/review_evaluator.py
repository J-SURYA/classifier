"""Review evaluator — pure threshold logic, no I/O."""

from dataclasses import dataclass, field
from typing import List

from ..config import Config
from ..core.classifier import ClassificationResult
from ..core.outlier_scorer import OutlierResult
from ..core.quality_analyzer import ContentQuality


@dataclass
class ReviewResult:
    requires_review: bool
    review_reasons: List[str]
    auto_accept: bool
    outlier_score: float


@dataclass
class RejectionResult:
    assigned_category: str
    rejected_to_unknown: bool
    rejection_reasons: List[str] = field(default_factory=list)


def apply_confidence_rejection(classification: ClassificationResult) -> RejectionResult:
    """Apply confidence/margin gate and assign Unknown when prediction is uncertain."""
    reasons: List[str] = []
    top_confidence = classification.ranked_predictions[0].confidence_score
    low_top_probability = top_confidence < Config.UNKNOWN_CONFIDENCE_THRESHOLD
    top_class_ambiguity = (
        classification.score_margin < Config.UNKNOWN_AMBIGUITY_MARGIN_THRESHOLD
    )

    if low_top_probability:
        reasons.append("low_top_probability")

    if top_class_ambiguity:
        reasons.append("top_class_ambiguity")

    rejected_to_unknown = low_top_probability and top_class_ambiguity
    assigned = (
        Config.UNKNOWN_LABEL
        if rejected_to_unknown
        else classification.predicted_category
    )

    return RejectionResult(
        assigned_category=assigned,
        rejected_to_unknown=rejected_to_unknown,
        rejection_reasons=reasons,
    )


def evaluate_review(
    classification: ClassificationResult,
    quality: ContentQuality,
    outlier: OutlierResult,
) -> ReviewResult:
    """Return review flags based on classification, quality, and outlier signals."""
    reasons: List[str] = []

    top_confidence = classification.ranked_predictions[0].confidence_score

    if top_confidence < Config.LOW_CONFIDENCE_THRESHOLD:
        reasons.append("low_confidence")

    if classification.score_margin < Config.AMBIGUITY_MARGIN_THRESHOLD:
        reasons.append("ambiguous")

    if classification.multi_category_risk:
        reasons.append("multi_category_risk")

    if quality.content_length_words < Config.MIN_CONTENT_WORDS:
        reasons.append("insufficient_content")

    if quality.extraction_quality == "poor":
        reasons.append("poor_extraction")

    if outlier.predicted_distance == -1.0:
        reasons.append("unknown_outlier")
    elif outlier.predicted_distance > Config.HIGH_OUTLIER_THRESHOLD:
        reasons.append("high_outlier")

    # Page is geometrically closer to a different category's centroid
    if outlier.divergence > 0.10:
        reasons.append("possible_category_mismatch")

    requires_review = len(reasons) > 0
    return ReviewResult(
        requires_review=requires_review,
        review_reasons=reasons,
        auto_accept=not requires_review,
        outlier_score=outlier.predicted_distance,
    )
