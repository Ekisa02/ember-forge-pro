from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ember_forge.config import AppConfig
from ember_forge.data.dataset import generate_dataset, train_val_split, fit_scale_save
from ember_forge.models.net import MLP
from ember_forge.registry.local import Registry
from ember_forge.utils.logging import get_logger

logger = get_logger(__name__)


def _maybe_mlflow_log(params: Dict[str, Any], metrics: Dict[str, Any]):
    try:
        import mlflow  # type: ignore

        mlflow.set_experiment(params.get("experiment_name", "ember-forge"))
        with mlflow.start_run():
            for k, v in params.items():
                mlflow.log_param(k, v)
            for k, v in metrics.items():
                mlflow.log_metric(k, float(v))
    except Exception as e:  # noqa: BLE001
        logger.info("MLflow logging skipped: %s", e)


def train(config: AppConfig) -> Dict[str, Any]:
    torch.manual_seed(config.experiment.seed)
    np.random.seed(config.experiment.seed)

    # Generate synthetic data
    X, y = generate_dataset(n_samples=4000, n_features=config.model.input_dim, random_state=config.experiment.seed)
    X_train, X_val, y_train, y_val = train_val_split(X, y, test_size=config.experiment.test_size, seed=config.experiment.seed)

    # Prepare artifacts version directory (temporary; version assigned after evaluation)
    base_dir = Path(config.registry.base_dir)
    models_dir = base_dir / "models"
    tmp_dir = models_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Scale and persist scaler (within version dir for consistency)
    X_train_s, X_val_s, _ = fit_scale_save(X_train, X_val, artifacts_dir=tmp_dir)

    # Build model
    model = MLP(config.model.input_dim, config.model.hidden_dims, config.model.output_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr)

    # DataLoaders
    train_ds = TensorDataset(torch.from_numpy(X_train_s), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val_s), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.training.batch_size)

    # Train loop (CPU-friendly)
    model.train()
    for epoch in range(config.training.epochs):
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        logger.info("Epoch %d/%d - loss=%.4f", epoch + 1, config.training.epochs, avg_loss)

    # Evaluate
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            logits = model(xb)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    acc = correct / max(1, total)
    logger.info("Validation accuracy: %.4f", acc)

    # Prepare final version directory
    registry = Registry(base_dir=base_dir)
    version = registry.next_version()
    version_dir = models_dir / f"v{version}"
    if version_dir.exists():
        # Safety cleanup if re-running
        for p in version_dir.glob("*"):
            p.unlink()
    version_dir.mkdir(parents=True, exist_ok=True)

    # Move tmp scaler to version dir
    (tmp_dir / "scaler.joblib").replace(version_dir / "scaler.joblib")

    # Save model and metadata
    model_path = version_dir / "model.pt"
    torch.save(model.state_dict(), model_path)

    metadata = {
        "version": version,
        "input_dim": config.model.input_dim,
        "output_dim": config.model.output_dim,
        "hidden_dims": config.model.hidden_dims,
        "metrics": {
            "val_accuracy": acc,
        },
        "experiment": asdict(config.experiment),
    }
    with open(version_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved model and metadata to %s", version_dir)

    # Update registry (promote latest to production by default)
    registry.register_version(artifacts_dir=version_dir, metrics={"val_accuracy": acc})

    # Optional MLflow log
    _maybe_mlflow_log(
        params={
            "experiment_name": config.experiment.name,
            "input_dim": config.model.input_dim,
            "hidden_dims": ",".join(map(str, config.model.hidden_dims)),
            "output_dim": config.model.output_dim,
            "epochs": config.training.epochs,
            "batch_size": config.training.batch_size,
            "lr": config.training.lr,
        },
        metrics={"val_accuracy": acc},
    )

    # Cleanup tmp dir
    try:
        for p in tmp_dir.glob("*"):
            p.unlink()
        tmp_dir.rmdir()
    except Exception:
        pass

    return {"version": version, "val_accuracy": acc, "artifacts_dir": str(version_dir)}
