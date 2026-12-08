"""Pipeline C in the web demo: backend "c_light" in web/predictor.py.

models.json entry:
    {"id": "c_light", "name": "C: light real-time", "input": "keypoints",
     "config": "configs/c_light.yaml", "backend": "c_light",
     "checkpoint": "$TSL_DATA_ROOT/checkpoints/c_light_cnn/best.onnx"}      (or best.pt)

$VARS (from the environment or .env) and ~ are expanded; relative checkpoint paths are read
from the repo root. web/app.py hands over a clip already
through tsl.keypoints.prepare() and resample() for the YAML's `joints` and `frames`; the
feature settings come from the checkpoint itself, so the demo matches how the model was trained.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .common import ROOT
from .features import clip_features, num_joints


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


class CLightPredictor:
    def __init__(self, labels: list[str], checkpoint: str, frames: int = 32, **_: object) -> None:
        from tsl import config  # noqa: F401 - loads .env, so $TSL_DATA_ROOT below expands

        path = Path(os.path.expandvars(checkpoint)).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        if path.suffix == ".onnx":
            import onnxruntime as ort

            from .export_onnx import read_metadata

            self._sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            meta = read_metadata(self._sess)
            self._run = lambda x: self._sess.run(None, {"x": x})[0]
        else:
            import torch

            from .export_onnx import load_checkpoint

            model, meta = load_checkpoint(path)

            def run(x: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    return model(torch.from_numpy(x)).numpy()

            self._run = run
        if meta["labels"] != labels:
            raise ValueError("checkpoint labels differ from tsl.data.classes() (the shared class order)")
        self.labels = labels
        self.features = meta["features"]
        self.frames = int(frames)  # what the app resamples to (YAML); clip_features resamples again if needed
        self.joints = self.features["joints"]

    def predict(self, clip: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        from web.predictor import top_k_from_probs

        if clip.shape[1] != num_joints(self.joints):
            raise ValueError(
                f"clip has {clip.shape[1]} joints but the checkpoint was trained on joints={self.joints} "
                f"({num_joints(self.joints)}): set `joints: {self.joints}` in the model's config YAML"
            )
        x = clip_features(clip, self.features)[None]
        probs = _softmax(self._run(x)[0])
        return top_k_from_probs(self.labels, probs, top_k)
