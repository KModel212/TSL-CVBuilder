"""Predictor interface and backend implementations.

To plug in a real model, write a class with the same shape as ``Predictor`` and
register it in ``BACKENDS``. Each entry in ``models.json`` picks a backend by
name. The registry passes ``labels``, ``frames`` and ``size`` (from the pipeline
YAML), plus every extra field of the entry, as keyword arguments.

What ``predict`` receives (built by web/app.py from the rolling webcam buffer,
``frames`` steps across the window):
    input "keypoints": float32 (T, J, 4)  x, y, z, confidence for the joint set `joints`,
                       already through tsl.keypoints.prepare() and resample(). Build any
                       further features (motion, flatten) with the pipeline's own dataset code.
    input "rgb":       uint8 (T, size, size, 3) upper-body crops, RGB order, not normalised.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np


class Predictor(Protocol):
    frames: int

    def predict(self, clip: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """Return the top-k (gloss, prob) pairs, highest first."""
        ...


def top_k_from_probs(labels: list[str], probs: np.ndarray, k: int) -> list[tuple[str, float]]:
    idx = np.argsort(probs)[::-1][:k]
    return [(labels[i], float(probs[i])) for i in idx]


class MockPredictor:
    """Fake model for UI work: keeps one "dominant" class steady for a few seconds, then switches."""

    def __init__(
        self,
        labels: list[str],
        frames: int = 16,
        seed: int = 0,
        hold_seconds: float = 3.0,
        delay_ms: tuple[float, float] = (30, 80),
        **_: object,
    ) -> None:
        self.labels = labels
        self.frames = frames
        self.rng = np.random.default_rng(seed)
        self.hold_seconds = hold_seconds
        self.delay_ms = delay_ms
        self._dominant = int(self.rng.integers(len(labels)))
        self._since = time.monotonic()

    def predict(self, clip: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        time.sleep(random.uniform(*self.delay_ms) / 1000)
        now = time.monotonic()
        if now - self._since > self.hold_seconds:
            self._dominant = int(self.rng.integers(len(self.labels)))
            self._since = now
        logits = self.rng.normal(0, 1, len(self.labels))
        logits[self._dominant] += self.rng.uniform(3, 6)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        return top_k_from_probs(self.labels, probs, top_k)


class TorchPredictor:
    """Template for a real PyTorch model (not implemented yet).

    Example models.json entry:
        {"id": "a_stgcn", "name": "A: ST-GCN", "input": "keypoints",
         "config": "configs/a_stgcn.yaml", "backend": "torch",
         "checkpoint": "checkpoints/a_stgcn_joint/best.pt"}
    """

    def __init__(
        self,
        labels: list[str],
        checkpoint: str,
        frames: int = 16,
        size: int | None = None,
        device: str | None = None,
        **_: object,
    ) -> None:
        self.labels = labels
        self.frames = frames
        self.size = size
        # TODO: load the model, e.g.
        #   import torch
        #   self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        #   self.model = <build from pipelines/<x>/model.py>; load_state_dict(torch.load(checkpoint))
        raise NotImplementedError(
            f"TorchPredictor not implemented yet (checkpoint={checkpoint}). Edit web/predictor.py"
        )

    def predict(self, clip: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        # TODO: apply the SAME preprocessing as training (keypoint features / RGB mean-std),
        #   build a batch of 1, run under torch.no_grad(), softmax, then top_k_from_probs(...)
        raise NotImplementedError


def _c_light(**kwargs: object) -> Predictor:
    """Pipeline C (pipelines/c_light/predictor.py), imported only when a model uses it."""
    from pipelines.c_light.predictor import CLightPredictor

    return CLightPredictor(**kwargs)


BACKENDS: dict[str, Callable[..., Predictor]] = {
    "mock": MockPredictor,
    "torch": TorchPredictor,
    "c_light": _c_light,
}
