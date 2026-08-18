from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from ember_forge.config import load_config, AppConfig  # noqa: E402
from ember_forge.training.pipeline import train  # noqa: E402


def test_training_pipeline(tmp_path: Path):
    cfg = load_config(ROOT / "config" / "config.yaml")
    # Override registry base_dir to temp
    cfg = AppConfig(
        experiment=cfg.experiment,
        model=cfg.model,
        training=cfg.training,
        registry=type(cfg.registry)(base_dir=str(tmp_path / "artifacts"), promote_on_train=True),
        serving=cfg.serving,
    )
    # Reduce epochs for faster tests
    cfg.training.epochs = 1
    out = train(cfg)
    assert out["version"] == 1
    version_dir = Path(out["artifacts_dir"])  # type: ignore[index]
    assert (version_dir / "model.pt").exists()
    assert (version_dir / "scaler.joblib").exists()
    assert (version_dir / "metadata.json").exists()
