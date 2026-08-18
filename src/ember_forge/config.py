from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Any, Dict

import yaml


@dataclass
class ExperimentConfig:
    name: str
    seed: int
    test_size: float


@dataclass
class ModelConfig:
    input_dim: int
    hidden_dims: List[int]
    output_dim: int


@dataclass
class TrainingConfig:
    epochs: int
    batch_size: int
    lr: float


@dataclass
class RegistryConfig:
    base_dir: str
    promote_on_train: bool


@dataclass
class ServingConfig:
    host: str
    port: int


@dataclass
class AppConfig:
    experiment: ExperimentConfig
    model: ModelConfig
    training: TrainingConfig
    registry: RegistryConfig
    serving: ServingConfig


def _apply_env_overrides(cfg: Dict[str, Any]) -> Dict[str, Any]:
    # Simple env overrides, e.g., EPOCHS, LR, BATCH_SIZE, PORT
    epochs = os.getenv("EPOCHS")
    if epochs:
        cfg["training"]["epochs"] = int(epochs)
    lr = os.getenv("LR")
    if lr:
        cfg["training"]["lr"] = float(lr)
    batch_size = os.getenv("BATCH_SIZE")
    if batch_size:
        cfg["training"]["batch_size"] = int(batch_size)
    port = os.getenv("PORT")
    if port:
        cfg["serving"]["port"] = int(port)
    return cfg


def load_config(path: str | Path) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw = _apply_env_overrides(raw)
    return AppConfig(
        experiment=ExperimentConfig(**raw["experiment"]),
        model=ModelConfig(**raw["model"]),
        training=TrainingConfig(**raw["training"]),
        registry=RegistryConfig(**raw["registry"]),
        serving=ServingConfig(**raw["serving"]),
    )
