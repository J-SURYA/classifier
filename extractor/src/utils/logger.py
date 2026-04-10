"""Logging utilities for the extraction system."""
import logging
from pathlib import Path
from datetime import datetime

from ..config import Config


class Logger:
    """Simple logging utility."""
    
    _initialized = False
    
    @classmethod
    def _setup(cls):
        """Setup logging configuration."""
        if cls._initialized:
            return
        
        # Create log directory if needed
        Config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=getattr(logging, Config.LOG_LEVEL),
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(Config.LOG_FILE, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        cls._initialized = True
    
    @classmethod
    def info(cls, message: str):
        cls._setup()
        logging.info(message)
    
    @classmethod
    def error(cls, message: str):
        cls._setup()
        logging.error(message)
    
    @classmethod
    def warning(cls, message: str):
        cls._setup()
        logging.warning(message)
    
    @classmethod
    def debug(cls, message: str):
        cls._setup()
        logging.debug(message)
    
    @classmethod
    def category_start(cls, category: str):
        cls.info(f"\n{'='*60}")
        cls.info(f"Processing category: {category}")
        cls.info(f"{'='*60}")
    
    @classmethod
    def category_end(cls, category: str, success: int, failed: int):
        cls.info(f"Category '{category}' complete: {success} succeeded, {failed} failed")
    
    @classmethod
    def file_result(cls, filename: str, status: str, output_path: str = None, error: str = None):
        if status == "success":
            cls.info(f"  ✓ {filename} -> {output_path}")
        else:
            cls.error(f"  ✗ {filename}: {error}")