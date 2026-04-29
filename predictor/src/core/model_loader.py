"""Model loader — deserialises versioned classifier.pkl with lazy SBERT."""

import time

import json
import pickle
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from ..config import Config
from ..utils.logger import Logger

_REQUIRED_KEYS = {
    "version",
    "sbert_model",
    "clf",
    "le",
    "centroids",
    "categories",
    "chunking_enabled",
    "chunk_size",
    "chunk_overlap",
}


class ModelLoader:
    """Loads and holds a single classifier artefact.

    SBERT weights are lazy-loaded on first access to keep CLI startup fast.
    """

    def __init__(self):
        self._artifact: Optional[dict] = None
        self._embedder = None  # lazy
        self._models_dir: Path = Config.MODELS_DIR
        self._load_seconds = 0.0
        self._sbert_load_seconds = 0.0
        self._embedder_lock = threading.Lock()

    def load(self, model_version: str = Config.DEFAULT_MODEL_VERSION) -> None:
        """Deserialise the requested model version.

        Raises ValueError on missing keys or unresolvable version.
        """
        pkl_path = self._resolve_path(model_version)
        Logger.info(f"Loading model: {pkl_path.name}")

        try:
            start = time.perf_counter()
            with open(pkl_path, "rb") as fh:
                artifact = pickle.load(fh)
            self._load_seconds = time.perf_counter() - start
        except Exception as exc:
            raise ValueError(f"Cannot load model from {pkl_path}: {exc}") from exc

        missing = _REQUIRED_KEYS - set(artifact.keys())
        if missing:
            raise ValueError(
                f"Model artefact is missing required keys: {', '.join(sorted(missing))}"
            )

        self._artifact = artifact
        Logger.success(
            f"Model ready — version: {artifact['version']}, "
            f"categories: {', '.join(artifact['categories'])}"
        )

    def _resolve_path(self, model_version: str) -> Path:
        """Resolve version string to an absolute .pkl path."""
        if model_version == "latest":
            latest_path = self._models_dir / Config.LATEST_FILE
            if not latest_path.exists():
                # Fall back to newest pkl by name sort
                pkls = sorted(self._models_dir.glob("classifier_v*.pkl"))
                if not pkls:
                    raise ValueError(
                        f"No model files found in {self._models_dir}. "
                        "Run the trainer first."
                    )
                return pkls[-1]
            try:
                latest = json.loads(latest_path.read_text(encoding="utf-8"))
                rel = latest["model_file"]
                return Config.BASE_DIR / rel
            except Exception as exc:
                raise ValueError(f"Cannot read latest.json: {exc}") from exc

        # Explicit version passed (e.g. "v20260416_143022_93p83_a3f2c1")
        pkl_name = f"classifier_{model_version}.pkl"
        path = self._models_dir / pkl_name
        if not path.exists():
            raise ValueError(f"Model not found: {path}")
        return path

    @property
    def embedder(self):
        """Lazy-load SentenceTransformer on first access."""
        if self._embedder is None:
            with self._embedder_lock:
                if self._embedder is None:
                    from sentence_transformers import SentenceTransformer

                    Logger.info(f"Loading SBERT: {self._artifact['sbert_model']}")
                    start = time.perf_counter()
                    self._embedder = SentenceTransformer(self._artifact["sbert_model"])
                    self._sbert_load_seconds = time.perf_counter() - start
                    Logger.info(f"SBERT load time: {self._sbert_load_seconds:.4f}s")
        return self._embedder

    @property
    def clf(self) -> LogisticRegression:
        return self._artifact["clf"]

    @property
    def le(self) -> LabelEncoder:
        return self._artifact["le"]

    @property
    def centroids(self) -> Dict[str, np.ndarray]:
        return self._artifact["centroids"]

    @property
    def categories(self) -> List[str]:
        return self._artifact["categories"]

    @property
    def chunking_config(self) -> dict:
        return {
            "enabled": self._artifact["chunking_enabled"],
            "chunk_size": self._artifact["chunk_size"],
            "chunk_overlap": self._artifact["chunk_overlap"],
        }

    @property
    def version(self) -> str:
        return self._artifact["version"]

    @property
    def sbert_model_name(self) -> str:
        return self._artifact["sbert_model"]

    @property
    def temperature(self) -> float:
        return float(self._artifact.get("temperature", Config.TEMPERATURE))

    @property
    def postprocess_params(self) -> dict:
        return self._artifact.get("postprocess_params", {})

    @property
    def load_seconds(self) -> float:
        return float(self._load_seconds)

    @property
    def sbert_load_seconds(self) -> float:
        return float(self._sbert_load_seconds)
