"""Model registry: reads models.json, loads each model on first use, and caches it.

Each models.json entry:
    id, name      shown in the UI (keys 1/2/3 follow the order in the file)
    input         "keypoints" (MediaPipe) or "rgb" (upper-body crop)
    config        pipeline YAML in configs/; `frames`, `joints` (keypoints) and `size` (rgb)
                  are read from it
    backend       key in predictor.BACKENDS
    default       optional, true for the model selected on first visit
    anything else is passed to the backend constructor (checkpoint, seed, ...)
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from tsl.keypoints import JOINT_SETS

from .predictor import BACKENDS, Predictor

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_PATH = Path(__file__).resolve().parent / "models.json"
INPUT_TYPES = ("keypoints", "rgb")
_META_KEYS = {"id", "name", "input", "config", "backend", "default", "frames", "size", "joints"}


class ModelLoadError(Exception):
    pass


@dataclass
class ModelSpec:
    id: str
    name: str
    input: str
    backend: str
    frames: int
    size: int | None
    config_path: str | None
    joints: str = "upper68"  # tsl.keypoints.JOINT_SETS, for keypoint input
    kwargs: dict = field(default_factory=dict)

    def public(self, loaded: bool) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "input": self.input,
            "backend": self.backend,
            "frames": self.frames,
            "size": self.size,
            "joints": self.joints if self.input == "keypoints" else None,
            "config": self.config_path,
            "loaded": loaded,
        }


def _read_pipeline_config(path: str | None) -> dict:
    if not path:
        return {}
    full = (ROOT / path) if not os.path.isabs(path) else Path(path)
    with open(full, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _build_spec(entry: dict) -> ModelSpec:
    model_id = entry["id"]
    input_type = entry.get("input", "keypoints")
    if input_type not in INPUT_TYPES:
        raise ValueError(f"Model '{model_id}': input must be one of {INPUT_TYPES}, got '{input_type}'")
    cfg = _read_pipeline_config(entry.get("config"))
    # values in models.json win over the pipeline YAML
    frames = int(entry.get("frames", cfg.get("frames", 16)))
    size = entry.get("size", cfg.get("size", 224 if input_type == "rgb" else None))
    joints = entry.get("joints", cfg.get("joints", "upper68"))
    if input_type == "keypoints" and joints not in JOINT_SETS:
        raise ValueError(f"Model '{model_id}': joints must be one of {tuple(JOINT_SETS)}")
    return ModelSpec(
        id=model_id,
        name=entry.get("name", model_id),
        input=input_type,
        backend=entry["backend"],
        frames=frames,
        size=int(size) if size is not None else None,
        config_path=entry.get("config"),
        joints=joints,
        kwargs={k: v for k, v in entry.items() if k not in _META_KEYS},
    )


class ModelRegistry:
    def __init__(self, labels: list[str], config_path: str | os.PathLike | None = None) -> None:
        self.labels = labels
        path = Path(config_path or os.environ.get("TSL_MODELS") or DEFAULT_MODELS_PATH)
        with open(path, encoding="utf-8") as f:
            entries = json.load(f)
        if not entries:
            raise ValueError(f"{path} contains no models")
        self.specs: dict[str, ModelSpec] = {}
        for e in entries:
            spec = _build_spec(e)
            self.specs[spec.id] = spec
        defaults = [e["id"] for e in entries if e.get("default")]
        self.default_id: str = defaults[0] if defaults else entries[0]["id"]
        self._cache: dict[str, Predictor] = {}
        self._lock = threading.Lock()

    def list(self) -> list[dict]:
        return [s.public(loaded=s.id in self._cache) for s in self.specs.values()]

    def spec(self, model_id: str) -> ModelSpec:
        spec = self.specs.get(model_id)
        if spec is None:
            raise ModelLoadError(f"Unknown model '{model_id}'")
        return spec

    def get(self, model_id: str) -> Predictor:
        if model_id in self._cache:
            return self._cache[model_id]
        with self._lock:
            if model_id in self._cache:
                return self._cache[model_id]
            spec = self.spec(model_id)
            backend = BACKENDS.get(spec.backend)
            if backend is None:
                raise ModelLoadError(f"Model '{model_id}': unknown backend '{spec.backend}'")
            try:
                model = backend(labels=self.labels, frames=spec.frames, size=spec.size, **spec.kwargs)
            except Exception as e:  # report any load error to the UI
                raise ModelLoadError(f"Failed to load model '{model_id}': {e}") from e
            self._cache[model_id] = model
            return model
