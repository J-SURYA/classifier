"""Configuration for the predictor system."""

from pathlib import Path


class Config:
    # Paths
    BASE_DIR = Path(__file__).parent.parent.parent
    MODELS_DIR = BASE_DIR / "models"
    PREDICTION_DIR = BASE_DIR / "prediction"

    # Model
    LATEST_FILE = "latest.json"
    DEFAULT_MODEL_VERSION = "latest"

    # Inference defaults
    DEFAULT_CLASSIFICATION_RANK = 1

    # Concurrency
    MAX_CONCURRENT = 5

    # Scraper settings
    TIMEOUT = 30000
    MAX_RETRIES = 3
    ENABLE_SCROLL = True
    DELAY_BETWEEN_REQUESTS = 0.5
    MIN_CONTENT_LENGTH = 100

    # Review thresholds
    LOW_CONFIDENCE_THRESHOLD = 0.50
    AMBIGUITY_MARGIN_THRESHOLD = 0.15
    MULTI_CATEGORY_RISK_THRESHOLD = 0.25
    HIGH_OUTLIER_THRESHOLD = 0.40
    MIN_CONTENT_WORDS = 50

    # Confidence-based rejection
    UNKNOWN_LABEL = "Unknown"
    UNKNOWN_CONFIDENCE_THRESHOLD = 0.20
    UNKNOWN_AMBIGUITY_MARGIN_THRESHOLD = 0.2

    # Extraction quality thresholds
    GOOD_MIN_BLOCKS = 10
    GOOD_MIN_WORDS = 200

    # Boilerplate detection
    BOILERPLATE_INLINE_RATIO = 0.40

    # Evidence settings
    TOP_EVIDENCE_CHUNKS = 5
    TOP_TOPIC_TERMS = 10

    # Expected primary language
    PRIMARY_LANGUAGE = "en"

    # Index file
    INDEX_FILE = "index.jsonl"

    # Logging
    LOG_LEVEL = "INFO"
    LOG_FILE = BASE_DIR / "predictor.log"
