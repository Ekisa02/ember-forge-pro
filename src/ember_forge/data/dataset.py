from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from ember_forge.utils.logging import get_logger


logger = get_logger(__name__)


def generate_dataset(n_samples: int, n_features: int, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=max(0, n_features // 4),
        n_repeated=0,
        n_classes=2,
        random_state=random_state,
    )
    return X.astype(np.float32), y.astype(np.int64)


def train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def fit_scale_save(
    X_train: np.ndarray,
    X_val: np.ndarray,
    artifacts_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, artifacts_dir / "scaler.joblib")
    logger.info("Saved scaler to %s", artifacts_dir / "scaler.joblib")
    return X_train_scaled.astype(np.float32), X_val_scaled.astype(np.float32), scaler
