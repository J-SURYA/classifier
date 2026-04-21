"""Quality analyser — content quality and structure signals from data.json."""

from dataclasses import dataclass
from typing import Dict, List, Optional

from ..config import Config
from ..utils.logger import Logger


@dataclass
class ContentQuality:
    content_length_words: int
    content_length_chars: int
    extraction_quality: str  # "good" | "partial" | "poor"
    has_boilerplate_risk: bool
    language_detected: str
    is_primary_language_match: bool


@dataclass
class StructureResult:
    block_type_distribution: Dict[str, int]
    has_code_blocks: bool
    has_tables: bool
    heading_depth: int
    structured_content_ratio: float


def analyze_quality(text: str, data_json: dict) -> ContentQuality:
    """Derive content quality signals from extracted text and data.json."""
    stats = data_json.get("statistics", {})
    block_types = stats.get("block_types", {})
    total_blocks = stats.get("total_blocks", 0)
    total_words = stats.get("total_words", 0)

    # Word / char counts from raw text (source of truth for model input)
    word_count = len(text.split())
    char_count = len(text)

    # Extraction quality
    quality = _extraction_quality(total_blocks, total_words)

    # Boilerplate risk — inline blocks dominate
    inline_count = block_types.get("inline", 0)
    boilerplate_risk = (
        (inline_count / total_blocks) > Config.BOILERPLATE_INLINE_RATIO
        if total_blocks > 0
        else False
    )

    # Language detection
    lang = _detect_language(text)

    return ContentQuality(
        content_length_words=word_count,
        content_length_chars=char_count,
        extraction_quality=quality,
        has_boilerplate_risk=boilerplate_risk,
        language_detected=lang,
        is_primary_language_match=(lang == Config.PRIMARY_LANGUAGE),
    )


def analyze_structure(data_json: dict) -> StructureResult:
    """Derive structure signals from data.json — no re-parsing needed."""
    stats = data_json.get("statistics", {})
    block_types = stats.get("block_types", {})
    total_blocks = stats.get("total_blocks", 0)
    structured_content = data_json.get("structured_content", [])

    # Structured content ratio: (code + table + list) / total
    structured_count = (
        block_types.get("code", 0)
        + block_types.get("table", 0)
        + block_types.get("list", 0)
    )
    ratio = round(structured_count / total_blocks, 4) if total_blocks > 0 else 0.0

    # Deepest heading level used
    heading_depth = 0
    for block in structured_content:
        if block.get("type") == "heading":
            lvl = block.get("level", 0)
            if isinstance(lvl, int) and lvl > heading_depth:
                heading_depth = lvl

    return StructureResult(
        block_type_distribution=dict(block_types),
        has_code_blocks=block_types.get("code", 0) > 0,
        has_tables=block_types.get("table", 0) > 0,
        heading_depth=heading_depth,
        structured_content_ratio=ratio,
    )


def _extraction_quality(total_blocks: int, total_words: int) -> str:
    good_blocks = total_blocks >= Config.GOOD_MIN_BLOCKS
    good_words = total_words >= Config.GOOD_MIN_WORDS
    if good_blocks and good_words:
        return "good"
    if good_blocks or good_words:
        return "partial"
    return "poor"


def _detect_language(text: str) -> str:
    """Detect ISO 639-1 language code; returns 'unknown' on failure."""
    try:
        from langdetect import detect, DetectorFactory

        DetectorFactory.seed = 0
        return detect(text[:3000])
    except Exception:
        return "unknown"
