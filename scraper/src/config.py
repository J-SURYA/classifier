"""Configuration settings for the scraper."""
from pathlib import Path


class Config:
    # Paths
    BASE_DIR = Path(__file__).parent.parent.parent
    DATA_DIR = BASE_DIR / "data"
    OUTPUT_DIR = BASE_DIR / "output/result"
    
    # Browser settings
    TIMEOUT = 30000  # 30 seconds
    WAIT_UNTIL = "networkidle"
    
    # Concurrency
    MAX_CONCURRENT = 5
    DELAY_BETWEEN_REQUESTS = 0.5  # seconds
    
    # Retry settings
    MAX_RETRIES = 3
    RETRY_DELAY = 2  # seconds
    
    # Content thresholds
    MIN_CONTENT_LENGTH = 100
    
    # Scroll settings for lazy-loading
    ENABLE_SCROLL = True
    SCROLL_DELAY = 0.3  # seconds

    # Logging
    LOG_LEVEL = "INFO"
    LOG_FILE = BASE_DIR / "scraper.log"
