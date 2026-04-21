"""Embedder — mirrors model_trainer._encode_sync exactly for inference parity."""

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import numpy as np

from ..config import Config
from ..core.model_loader import ModelLoader

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from trainer.src.core.chunker import TextChunker

_executor = ThreadPoolExecutor(max_workers=Config.MAX_CONCURRENT)


async def embed(text: str, model_loader: ModelLoader) -> np.ndarray:
    """Return a single page-level embedding vector (async, offloaded to thread)."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, _embed_sync, text, model_loader)


def _embed_sync(text: str, model_loader: ModelLoader) -> np.ndarray:
    """Synchronous encode — same logic as ModelTrainer._encode_sync."""
    cfg = model_loader.chunking_config

    if cfg["enabled"]:
        chunker = TextChunker(
            chunk_size=cfg["chunk_size"],
            overlap=cfg["chunk_overlap"],
        )
        chunks = chunker.chunk_text(text)
    else:
        chunks = [text]

    embeddings = model_loader.embedder.encode(
        chunks,
        show_progress_bar=False,
        batch_size=32,
        convert_to_numpy=True,
    )
    return np.mean(embeddings, axis=0)


def embed_chunks_sync(chunks: List[str], model_loader: ModelLoader) -> np.ndarray:
    """Encode a pre-split list of chunks and return the averaged embedding."""
    embeddings = model_loader.embedder.encode(
        chunks,
        show_progress_bar=False,
        batch_size=32,
        convert_to_numpy=True,
    )
    return np.mean(embeddings, axis=0), embeddings
