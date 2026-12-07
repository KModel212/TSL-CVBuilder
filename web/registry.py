"""Model registry: reads models.json, loads each model on first use, and caches it."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from .predictor import BACKENDS, Predictor

DEFAULT_MODELS_PATH = Path(__file__).resolve().parent / "models.json"


class ModelLoadError(Exception):
    pass


class ModelRegistry:
    def __init__(self, labels: list[str], config_path: str | os.PathLike | None = None) -> None:
        self.labels = labels
        path = Path(config_path or os.environ.get("TSL_MODELS") or DEFAULT_MODELS_PATH)
        with open(path, encoding="utf-8") as f:
            entries = json.load(f)
        if not entries:
            raise ValueError(f"{path} contains no models")
        self.configs: dict[str, dict] = {e["id"]: e for e in entries}
        self.default_id: str = entries[0]["id"]
        self._cache: dict[str, Predictor] = {}
        self._lock = threading.Lock()

    def list(self) -> list[dict]:
        return [
            {
                "id": c["id"],
                "name": c.get("name", c["id"]),
                "backend": c["backend"],
                "clip_len": c.get("clip_len", 16),
                "loaded": c["id"] in self._cache,
            }
            for c in self.configs.values()
        ]

    def get(self, model_id: str) -> Predictor:
        if model_id in self._cache:
            return self._cache[model_id]
        with self._lock:
            if model_id in self._cache:
                return self._cache[model_id]
            cfg = self.configs.get(model_id)
            if cfg is None:
                raise ModelLoadError(f"Unknown model '{model_id}'")
            backend = BACKENDS.get(cfg["backend"])
            if backend is None:
                raise ModelLoadError(f"Model '{model_id}': unknown backend '{cfg['backend']}'")
            kwargs = {k: v for k, v in cfg.items() if k not in ("id", "name", "backend")}
            try:
                model = backend(labels=self.labels, **kwargs)
            except Exception as e:  # report any load error to the UI
                raise ModelLoadError(f"Failed to load model '{model_id}': {e}") from e
            self._cache[model_id] = model
            return model
