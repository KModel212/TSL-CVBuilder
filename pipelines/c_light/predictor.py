"""Pipeline C in the web demo: backend "c_light" in web/predictor.py.

models.json entry:
    {"id": "c_light", "name": "C: light real-time", "input": "keypoints",
     "config": "configs/c_light.yaml", "backend": "c_light",
     "checkpoint": "checkpoints/c_light_cnn/best.onnx"}      (or best.pt)

Relative checkpoint paths are read from the repo root. The feature settings come from the
checkpoint itself (not the YAML), so the demo always matches how the model was trained.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import ROOT
from .features import clip_features


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


class CLightPredictor:
    def __init__(self, labels: list[str], checkpoint: str, frames: int = 32, **_: object) -> None:
        path = Path(checkpoint)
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
            raise ValueError("checkpoint labels differ from tsl_one_s_dataset.json gloss order")
        self.labels = labels
        self.features = meta["features"]
        self.frames = int(self.features["frames"])  # the app samples this many frames

    def predict(
        self, clip: np.ndarray, top_k: int = 5, frame_size: tuple[int, int] | None = None
    ) -> list[tuple[str, float]]:
        from web.predictor import top_k_from_probs

        aspect = frame_size[0] / frame_size[1] if frame_size else 1.0
        x = clip_features(clip, self.features, aspect)[None]
        probs = _softmax(self._run(x)[0])
        return top_k_from_probs(self.labels, probs, top_k)
