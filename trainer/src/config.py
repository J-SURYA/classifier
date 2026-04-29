"""Configuration for the trainer system."""
from pathlib import Path


class Config:
    # Paths
    BASE_DIR = Path(__file__).parent.parent.parent
    OUTPUT_DIR = BASE_DIR / "output/result"
    MODELS_DIR = BASE_DIR / "models"
    
    # Source files
    EXTRACTOR_REPORT = "extractor.json"
    EXTRACTED_TEXT = "data.txt"
    
    # Train/test split
    TRAIN_RATIO = 0.80
    MIN_CONTENT_WORDS = 200
    MIN_USABLE_PAGES_PER_CATEGORY = 40
    
    # Model settings
    SBERT_MODEL = "all-MiniLM-L6-v2"
    RANDOM_SEED = 42
    MAX_CONCURRENT = 4
    DEFAULT_TEMPERATURE = 1.0
    TEMP_GRID_MIN = 0.6
    TEMP_GRID_MAX = 2.0
    TEMP_GRID_STEPS = 15
    
    # Chunking settings
    ENABLE_CHUNKING = True
    CHUNK_SIZE = 200
    CHUNK_OVERLAP = 50
    MAX_CHUNKS_PER_PAGE = 50
    
    # Versioned output
    MODEL_FILE_TEMPLATE = "classifier_{version}.pkl"
    REPORT_FILE_TEMPLATE = "trainer_{version}.json"
    LATEST_FILE = "latest.json"
    MAX_MODEL_VERSIONS = 10
    
    # Logging
    LOG_LEVEL = "INFO"
    LOG_FILE = BASE_DIR / "training.log"