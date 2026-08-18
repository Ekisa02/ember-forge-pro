from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException

from ember_forge.config import load_config
from ember_forge.models.net import MLP
from ember_forge.registry.local import Registry
from ember_forge.serving.schemas import PredictRequest, PredictResponse, HealthResponse, MetadataResponse
from ember_forge.utils.logging import get_logger

logger = get_logger(__name__)


class ModelServer:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.version: Optional[int] = None
        self.model: Optional[MLP] = None
        self.scaler = None
        self.metadata: Optional[dict] = None

    def load_production(self):
        registry = Registry(base_dir=self.base_dir)
        entry = registry.get_production() or registry.get_latest()
        if not entry:
            logger.warning("No model available in registry.")
            self.version = None
            self.model = None
            self.scaler = None
            self.metadata = None
            return
        version = entry["version"]
        dir_path = Path(entry["dir"]).resolve()
        meta_path = dir_path / "metadata.json"
        scaler_path = dir_path / "scaler.joblib"
        model_path = dir_path / "model.pt"
        if not (meta_path.exists() and scaler_path.exists() and model_path.exists()):
            logger.error("Artifacts missing for version v%s.", version)
            raise RuntimeError("Incomplete artifacts")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.scaler = joblib.load(scaler_path)
        input_dim = int(self.metadata["input_dim"])  # type: ignore[index]
        hidden_dims = list(map(int, self.metadata["hidden_dims"]))  # type: ignore[index]
        output_dim = int(self.metadata["output_dim"])  # type: ignore[index]
        model = MLP(input_dim, hidden_dims, output_dim)
        state = torch.load(model_path, map_location=torch.device("cpu"))
        model.load_state_dict(state)
        model.eval()
        self.model = model
        self.version = version
        logger.info("Loaded production model v%s from %s", version, dir_path)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model not loaded")
        Xs = self.scaler.transform(X.astype(np.float32))
        with torch.no_grad():
            logits = self.model(torch.from_numpy(Xs))
            probs = F.softmax(logits, dim=1).numpy()
            preds = probs.argmax(axis=1)
        return preds, probs


def create_app(config_path: str = "config/config.yaml") -> FastAPI:
    cfg = load_config(config_path)
    app = FastAPI(title="ember-forge", version="0.1.0")
    server = ModelServer(base_dir=Path(cfg.registry.base_dir))

    @app.on_event("startup")
    def _load_model():  # noqa: D401
        try:
            server.load_production()
        except Exception as e:  # noqa: BLE001
            logger.warning("Startup load failed: %s", e)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok" if server.model else "cold", model_version=server.version)

    @app.get("/metadata", response_model=MetadataResponse)
    def metadata() -> MetadataResponse:
        if server.metadata is None:
            return MetadataResponse(model_version=None, input_dim=None, output_dim=None, metrics=None)
        return MetadataResponse(
            model_version=server.version,
            input_dim=server.metadata.get("input_dim"),
            output_dim=server.metadata.get("output_dim"),
            metrics=server.metadata.get("metrics"),
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        if not server.model:
            raise HTTPException(status_code=503, detail="Model not loaded")
        X = np.array(req.inputs, dtype=np.float32)
        # Basic shape validation
        expected = int(server.metadata.get("input_dim", X.shape[1])) if server.metadata else X.shape[1]
        if X.ndim != 2 or X.shape[1] != expected:
            raise HTTPException(status_code=400, detail=f"Each input must have {expected} features")
        preds, probs = server.predict(X)
        return PredictResponse(
            predictions=preds.tolist(),
            probabilities=probs.tolist(),
            model_version=server.version or -1,
        )

    @app.post("/reload")
    def reload_model():
        try:
            server.load_production()
            return {"status": "reloaded", "model_version": server.version}
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(e))

    return app
