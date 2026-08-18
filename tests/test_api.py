from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402
from ember_forge.serving.app import create_app  # noqa: E402
from ember_forge.training.pipeline import train  # noqa: E402
from ember_forge.config import load_config, AppConfig  # noqa: E402


def test_api_predict(tmp_path: Path):
    # Prepare artifacts by training once
    cfg = load_config(ROOT / "config" / "config.yaml")
    cfg = AppConfig(
        experiment=cfg.experiment,
        model=cfg.model,
        training=cfg.training,
        registry=type(cfg.registry)(base_dir=str(tmp_path / "artifacts"), promote_on_train=True),
        serving=cfg.serving,
    )
    cfg.training.epochs = 1
    train(cfg)

    # Wire app to use the temp artifacts via config copy
    cfg_path = tmp_path / "config.yaml"
    cfg_dict = {
        "experiment": {
            "name": cfg.experiment.name,
            "seed": cfg.experiment.seed,
            "test_size": cfg.experiment.test_size,
        },
        "model": {
            "input_dim": cfg.model.input_dim,
            "hidden_dims": cfg.model.hidden_dims,
            "output_dim": cfg.model.output_dim,
        },
        "training": {
            "epochs": cfg.training.epochs,
            "batch_size": cfg.training.batch_size,
            "lr": cfg.training.lr,
        },
        "registry": {
            "base_dir": str(tmp_path / "artifacts"),
            "promote_on_train": True,
        },
        "serving": {
            "host": cfg.serving.host,
            "port": cfg.serving.port,
        },
    }
    cfg_path.write_text(json.dumps(cfg_dict))

    app = create_app(str(cfg_path))
    client = TestClient(app)

    # metadata
    r = client.get("/metadata")
    assert r.status_code == 200
    meta = r.json()
    assert meta["input_dim"] == cfg.model.input_dim

    # predict with zeros
    dims = meta["input_dim"]
    payload = {"inputs": [[0.0 for _ in range(dims)], [0.1 for _ in range(dims)]]}
    rp = client.post("/predict", json=payload)
    assert rp.status_code == 200
    out = rp.json()
    assert len(out["predictions"]) == 2
    assert len(out["probabilities"]) == 2
