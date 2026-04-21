"""Evidence analyser — all signals derived from the trained model artefact."""

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import numpy as np

from ..config import Config
from ..core.model_loader import ModelLoader
from ..core.classifier import ClassificationResult

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from trainer.src.core.chunker import TextChunker  # noqa: E402

# Common stopwords for candidate term filtering
_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "from",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "has",
    "have",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "can",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "i",
    "we",
    "you",
    "he",
    "she",
    "they",
    "not",
    "no",
    "so",
    "as",
    "if",
    "then",
    "than",
    "when",
    "where",
    "which",
    "who",
    "how",
    "also",
    "more",
    "about",
    "into",
    "after",
    "before",
    "over",
    "up",
    "out",
    "all",
    "their",
    "there",
    "what",
    "just",
    "been",
    "page",
    "click",
    "read",
    "learn",
    "use",
    "get",
    "see",
    "our",
    "your",
    "his",
    "her",
    "any",
    "some",
    "other",
    "new",
    "time",
}

# URL path segments to ignore
_URL_NOISE = {
    "www",
    "com",
    "org",
    "net",
    "io",
    "html",
    "htm",
    "php",
    "index",
    "home",
    "page",
    "en",
    "us",
    "uk",
    "docs",
    "doc",
    "api",
    "v1",
    "v2",
    "v3",
}


@dataclass
class EvidenceResult:
    top_evidence_phrases: List[str]
    category_keywords_matched: Dict[str, float]
    dominant_topic_terms: List[str]
    heading_signals: List[str]
    url_signal: str


def analyze_evidence(
    text: str,
    structured_content: List[dict],
    url: str,
    classification: ClassificationResult,
    model_loader: ModelLoader,
    page_embedding: np.ndarray,
) -> EvidenceResult:
    """Compute all evidence signals using the trained model artefact."""

    # Build chunks once — reused by multiple signals
    cfg = model_loader.chunking_config
    chunker = TextChunker(
        chunk_size=cfg["chunk_size"],
        overlap=cfg["chunk_overlap"],
    )
    chunks = chunker.chunk_text(text) if cfg["enabled"] else [text]

    # Encode chunks — needed for coef_ scoring
    chunk_embeddings = model_loader.embedder.encode(
        chunks,
        show_progress_bar=False,
        batch_size=32,
        convert_to_numpy=True,
    )

    return EvidenceResult(
        top_evidence_phrases=_top_evidence_phrases(
            chunks, chunk_embeddings, classification.predicted_category, model_loader
        ),
        category_keywords_matched=_category_keywords(classification),
        dominant_topic_terms=_dominant_topic_terms(
            text, page_embedding, classification.predicted_category, model_loader
        ),
        heading_signals=_heading_signals(structured_content),
        url_signal=_url_signal(url),
    )


def _top_evidence_phrases(
    chunks: List[str],
    chunk_embeddings: np.ndarray,
    predicted_category: str,
    model_loader: ModelLoader,
) -> List[str]:
    """Return chunks whose embedding most activates the predicted category
    relative to all other categories — contrastive coef scoring."""
    classes = list(model_loader.le.classes_)
    if predicted_category not in classes:
        return []

    pred_idx = classes.index(predicted_category)
    other_idxs = [i for i in range(len(classes)) if i != pred_idx]

    pred_weights = model_loader.clf.coef_[pred_idx]  # [384]
    other_weights = model_loader.clf.coef_[other_idxs].mean(axis=0)  # [384]

    # Contrastive score per chunk: aligned with predicted, away from others
    contrast_scores = (
        chunk_embeddings @ pred_weights - chunk_embeddings @ other_weights
    )

    n = min(Config.TOP_EVIDENCE_CHUNKS, len(chunks))
    top_ix = np.argsort(contrast_scores)[::-1][:n]

    # Truncate each chunk to 200 chars for readability
    return [chunks[i][:200].strip() for i in top_ix]


def _category_keywords(classification: ClassificationResult) -> Dict[str, float]:
    """Return raw LR decision scores per category."""
    return {
        cat: round(score, 4)
        for cat, score in classification.raw_decision_scores.items()
    }


def _dominant_topic_terms(
    text: str,
    page_embedding: np.ndarray,
    predicted_category: str,
    model_loader: ModelLoader,
) -> List[str]:
    """Return the page's candidate terms whose embeddings are most similar
    to the predicted category's centroid — semantically representative terms."""
    centroid = model_loader.centroids.get(predicted_category)
    if centroid is None:
        return []

    candidates = _extract_candidate_terms(text)
    if not candidates:
        return []

    term_embeddings = model_loader.embedder.encode(
        candidates,
        show_progress_bar=False,
        batch_size=64,
        convert_to_numpy=True,
    )

    # Cosine similarity to centroid
    centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-9)
    sims = term_embeddings @ centroid_norm

    # Normalise term vectors
    norms = np.linalg.norm(term_embeddings, axis=1, keepdims=True) + 1e-9
    sims = (term_embeddings / norms) @ centroid_norm

    n = min(Config.TOP_TOPIC_TERMS, len(candidates))
    top_ix = np.argsort(sims)[::-1][:n]
    return [candidates[i] for i in top_ix]


def _extract_candidate_terms(text: str) -> List[str]:
    """Extract unigrams and bigrams, filtering stopwords and short tokens."""
    # Lowercase, keep only word chars
    words = re.findall(r"\b[a-z][a-z0-9\-]{2,}\b", text.lower())
    words = [w for w in words if w not in _STOPWORDS]

    seen: Dict[str, int] = {}
    for w in words:
        seen[w] = seen.get(w, 0) + 1

    # Bigrams
    bigrams: Dict[str, int] = {}
    for i in range(len(words) - 1):
        bg = f"{words[i]} {words[i+1]}"
        bigrams[bg] = bigrams.get(bg, 0) + 1

    # Keep terms appearing at least twice
    unigrams = [w for w, c in seen.items() if c >= 2]
    bgs = [b for b, c in bigrams.items() if c >= 2]
    return (unigrams + bgs)[:300]


def _heading_signals(structured_content: List[dict]) -> List[str]:
    """Extract H1-H3 heading text from structured_content blocks."""
    return [
        block["content"]
        for block in structured_content
        if block.get("type") == "heading"
        and isinstance(block.get("level"), int)
        and block["level"] <= 3
        and block.get("content", "").strip()
    ]


def _url_signal(url: str) -> str:
    """Extract meaningful path segments from the URL."""
    try:
        path = urlparse(url).path
        segments = [
            s
            for s in path.split("/")
            if s and not s.isdigit() and s.lower() not in _URL_NOISE and len(s) > 1
        ]
        return "/".join(segments) if segments else ""
    except Exception:
        return ""
