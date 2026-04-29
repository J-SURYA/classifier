"""Configuration for the extraction system."""
from pathlib import Path


class Config:
    # Paths
    BASE_DIR = Path(__file__).parent.parent.parent
    OUTPUT_DIR = BASE_DIR / "output/result"
    
    # Concurrency settings
    MAX_CONCURRENT = 5  # Number of files to process concurrently
    MAX_CONCURRENT_CATEGORIES = 3  # Number of categories to process concurrently
    
    # Extraction settings
    MIN_TEXT_LENGTH = 10
    PRESERVE_STRUCTURE = True
    INCLUDE_METADATA = True
    
    # File names
    PARSED_FILE = "parsed.html"
    SCRAPER_REPORT = "scraper.json"
    EXTRACTOR_REPORT = "extractor.json"
    
    # Output formats
    OUTPUT_FORMATS = ["json", "txt"]  # Both structured and plain text
    
    # Logging
    LOG_LEVEL = "INFO"
    LOG_FILE = BASE_DIR / "extraction.log"