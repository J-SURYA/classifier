"""Outlier scorer — cosine distance between page embedding and category centroids."""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from ..core.model_loader import ModelLoader
from ..utils.logger import Logger


@dataclass
class OutlierResult:
    predicted_distance: float  # cosine dist to predicted category centroid
    nearest_category: str  # category whose centroid is closest overall
    nearest_distance: float  # distance to that nearest centroid
    divergence: float  # predicted_distance - nearest_distance


def score_outlier(
    embedding: np.ndarray,
    predicted_category: str,
    model_loader: ModelLoader,
) -> OutlierResult:
    """Compute outlier signals for the predicted category."""
    centroids = model_loader.centroids

    if not centroids:
        Logger.warning("No centroids in model artefact — outlier scoring unavailable.")
        return OutlierResult(
            predicted_distance=-1.0,
            nearest_category="",
            nearest_distance=-1.0,
            divergence=0.0,
        )

    all_distances: Dict[str, float] = {}
    for cat, centroid in centroids.items():
        all_distances[cat] = _cosine_distance(embedding, centroid)

    # Distance to the predicted category's centroid
    if predicted_category not in all_distances:
        Logger.warning(
            f"No centroid for predicted category '{predicted_category}'. "
            "Outlier score unavailable."
        )
        predicted_dist = -1.0
    else:
        predicted_dist = all_distances[predicted_category]

    # Nearest centroid across ALL categories
    nearest_cat = min(all_distances, key=all_distances.__getitem__)
    nearest_dist = all_distances[nearest_cat]

    # Divergence — positive means the page is geometrically closer
    # to a different category than the one predicted.
    divergence = (
        round(predicted_dist - nearest_dist, 6) if predicted_dist != -1.0 else 0.0
    )

    return OutlierResult(
        predicted_distance=round(predicted_dist, 6) if predicted_dist != -1.0 else -1.0,
        nearest_category=nearest_cat,
        nearest_distance=round(nearest_dist, 6),
        divergence=divergence,
    )


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """1 - cosine_similarity, clamped to [0, 1]."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 1.0
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    # Clamp for floating-point safety
    return float(np.clip(1.0 - sim, 0.0, 1.0))
