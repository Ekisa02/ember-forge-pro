from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from ember_forge.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Registry:
    base_dir: Path

    @property
    def path(self) -> Path:
        return self.base_dir / "registry.json"

    def _load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"versions": [], "production": None}
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: Dict[str, Any]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def next_version(self) -> int:
        data = self._load()
        versions = data.get("versions", [])
        return (max([v["version"] for v in versions]) + 1) if versions else 1

    def register_version(self, artifacts_dir: Path, metrics: Dict[str, Any]) -> int:
        data = self._load()
        version = self.next_version()
        entry = {
            "version": version,
            "dir": str(artifacts_dir),
            "metrics": metrics,
            "created_at": datetime.utcnow().isoformat() + "Z",
        }
        data.setdefault("versions", []).append(entry)
        # Default promotion policy: promote the latest version
        data["production"] = version
        self._save(data)
        logger.info("Registered version v%s and promoted to production.", version)
        return version

    def get_production(self) -> Optional[Dict[str, Any]]:
        data = self._load()
        prod = data.get("production")
        if not prod:
            return None
        for v in data.get("versions", []):
            if v["version"] == prod:
                return v
        return None

    def get_latest(self) -> Optional[Dict[str, Any]]:
        data = self._load()
        if not data.get("versions"):
            return None
        latest = max(data["versions"], key=lambda v: v["version"])
        return latest
