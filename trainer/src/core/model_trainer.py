"""Model trainer using Sentence-BERT and Logistic Regression with chunking support."""
import hashlib
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from ..config import Config
from ..core.data_loader import Page
from ..utils.logger import Logger


@dataclass
class TrainResult:
    """Outcome of a single training run."""
    accuracy: float
    classification_report: str
    confusion_matrix: List[List[int]]
    categories: List[str]
    train_count: int
    test_count: int
    model_path: str
    version: str = ""
    per_category_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)


class ModelTrainer:
    """Trains SBERT + Logistic Regression classifier with chunking support."""
    
    def __init__(self):
        self.embedder = None
        self.clf = None
        self.le = None
        self.centroids = {}
        self.categories = []
        self.temperature = Config.DEFAULT_TEMPERATURE
    
    def _encode(self, pages: List[Page], label: str) -> Tuple[np.ndarray, List[str]]:
        """Encode pages, with chunking computes average embeddings across chunks."""
        all_embeddings = []
        all_labels = []
        
        for page in pages:
            if Config.ENABLE_CHUNKING and page.chunk_count > 1:
                
                # Encode each chunk separately
                chunk_embeddings = self.embedder.encode(
                    page.chunks,
                    show_progress_bar=False,
                    batch_size=32,
                    convert_to_numpy=True,
                )
                
                # Average chunk embeddings to get page-level embedding
                page_embedding = np.mean(chunk_embeddings, axis=0)
            else:
                # Encode full text
                page_embedding = self.embedder.encode(
                    [page.text],
                    show_progress_bar=False,
                    batch_size=32,
                    convert_to_numpy=True,
                )[0]
            
            all_embeddings.append(page_embedding)
            all_labels.append(page.category)
        
        return np.array(all_embeddings), all_labels
    
    def train(self, train_pages: List[Page], test_pages: List[Page]) -> TrainResult:
        """Full training pipeline with chunking support."""
        if not train_pages:
            Logger.error("No training pages provided.")
            return None
        
        Logger.info(f"Loading SBERT model: {Config.SBERT_MODEL}")
        self.embedder = SentenceTransformer(Config.SBERT_MODEL)
        
        total_train_chunks = sum(p.chunk_count for p in train_pages)
        total_test_chunks = sum(p.chunk_count for p in test_pages)
        
        if Config.ENABLE_CHUNKING:
            Logger.info(f"Encoding {len(train_pages)} training pages ({total_train_chunks} chunks)...")
        else:
            Logger.info(f"Encoding {len(train_pages)} training pages...")
        
        X_train, train_labels = self._encode(train_pages, "train")
        
        if test_pages:
            if Config.ENABLE_CHUNKING:
                Logger.info(f"Encoding {len(test_pages)} test pages ({total_test_chunks} chunks)...")
            else:
                Logger.info(f"Encoding {len(test_pages)} test pages...")
            X_test, test_labels = self._encode(test_pages, "test")
        else:
            X_test = np.empty((0, X_train.shape[1]))
            test_labels = []
        
        self.le = LabelEncoder()
        self.le.fit(train_labels + test_labels)
        self.categories = list(self.le.classes_)
        y_train = self.le.transform(train_labels)
        
        Logger.info("Fitting Logistic Regression...")
        self.clf = LogisticRegression(
            max_iter=1000,
            random_state=Config.RANDOM_SEED,
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
        )
        self.clf.fit(X_train, y_train)
        
        Logger.info("Computing category centroids...")
        self.centroids = self._compute_centroids(X_train, train_labels)

        Logger.info("Fitting temperature on validation split...")
        self.temperature = self._fit_temperature(X_test, test_labels)
        Logger.info(f"Temperature set to {self.temperature:.4f}")
        
        return self._evaluate(X_test, test_labels, len(train_pages), len(test_pages))
    
    def save(self, models_dir: Path = None, version: str = None) -> str:
        """Persist trained artefact."""
        models_dir = models_dir or Config.MODELS_DIR
        models_dir.mkdir(parents=True, exist_ok=True)
        version = version or self.generate_version(0.0)
        
        artefact = {
            "version": version,
            "sbert_model": Config.SBERT_MODEL,
            "clf": self.clf,
            "le": self.le,
            "centroids": self.centroids,
            "categories": self.categories,
            "temperature": float(self.temperature),
            "chunking_enabled": Config.ENABLE_CHUNKING,
            "chunk_size": Config.CHUNK_SIZE,
            "chunk_overlap": Config.CHUNK_OVERLAP,
        }
        
        model_file = Config.MODEL_FILE_TEMPLATE.format(version=version)
        model_path = models_dir / model_file
        with open(model_path, "wb") as f:
            pickle.dump(artefact, f)
        
        Logger.success(f"Model saved → {model_path}")
        return str(model_path)

    def generate_version(self, accuracy: float) -> str:
        """Create sortable model version string with timestamp, accuracy, and hash."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        acc_str = f"{accuracy * 100:.2f}".replace(".", "p")
        payload = pickle.dumps({"categories": self.categories})
        hash6 = hashlib.md5(payload).hexdigest()[:6]
        return f"v{ts}_{acc_str}_{hash6}"
    
    def _compute_centroids(self, X_train: np.ndarray, train_labels: List[str]) -> Dict[str, np.ndarray]:
        """Mean embedding vector for each category."""
        centroids = {}
        label_array = np.array(train_labels)
        
        for cat in self.categories:
            mask = label_array == cat
            if mask.sum() > 0:
                centroids[cat] = X_train[mask].mean(axis=0)
        
        return centroids
    
    def _evaluate(self, X_test: np.ndarray, test_labels: List[str], 
                  train_count: int, test_count: int) -> TrainResult:
        """Compute accuracy, report, and confusion matrix."""
        if test_count == 0 or X_test.shape[0] == 0:
            Logger.warning("No test pages available — skipping evaluation.")
            return TrainResult(
                accuracy=0.0,
                classification_report="",
                confusion_matrix=[],
                categories=self.categories,
                train_count=train_count,
                test_count=0,
                model_path="",
            )
        
        y_test = self.le.transform(test_labels)
        y_pred = self.clf.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(
            y_test, y_pred,
            target_names=self.le.classes_,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        Logger.success(f"Test accuracy: {accuracy:.2%}")
        Logger.info(f"\n{report}")
        
        return TrainResult(
            accuracy=accuracy,
            classification_report=report,
            confusion_matrix=cm,
            categories=self.categories,
            train_count=train_count,
            test_count=test_count,
            model_path="",
        )

    def _fit_temperature(self, X_val: np.ndarray, val_labels: List[str]) -> float:
        """Pick temperature with minimum NLL on validation logits."""
        if X_val.shape[0] == 0 or not val_labels:
            return Config.DEFAULT_TEMPERATURE

        y_val = self.le.transform(val_labels)
        logits = self._decision_logits(X_val)
        temps = np.linspace(Config.TEMP_GRID_MIN, Config.TEMP_GRID_MAX, Config.TEMP_GRID_STEPS)

        best_t = Config.DEFAULT_TEMPERATURE
        best_nll = float("inf")

        for t in temps:
            probs = self._softmax(logits / max(0.05, float(t)))
            nll = self._nll(y_val, probs)
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)

        return round(best_t, 6)

    def _decision_logits(self, X_val: np.ndarray) -> np.ndarray:
        """Return stable multi-class logits for temperature search."""
        logits = self.clf.decision_function(X_val)
        if logits.ndim == 1:
            logits = np.vstack([-logits, logits]).T
        return logits.astype(np.float64)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / (np.sum(exps, axis=1, keepdims=True) + 1e-12)

    @staticmethod
    def _nll(y_true: np.ndarray, probs: np.ndarray) -> float:
        idx = np.arange(y_true.shape[0])
        p = np.clip(probs[idx, y_true], 1e-12, 1.0)
        return float(-np.mean(np.log(p)))