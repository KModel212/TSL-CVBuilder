"""Prepared keypoints -> model input for Pipeline C. Used by training AND the web demo.

Input: a clip already through tsl.keypoints.prepare(): (T, J, 4) x, y, z, conf for the joint
set `joints` (aspect-correct, centred on the shoulders, in shoulder widths, gaps filled,
missing points exactly 0). The steps here, the same in training and the demo:

    1. (training only) a random temporal crop of the prepared clip, see dataset.py
    2. tsl.keypoints.resample() to `frames` frames; the demo's web/app.py already did this
    3. (training only) augment, see dataset.py
    4. features per frame: x, y (z optional) of every joint with conf >= conf_threshold,
       their motion (tsl.keypoints.motion), one "hand seen" flag per hand; (frames, feature_dim)
"""

from __future__ import annotations

import numpy as np

from tsl import keypoints as tsl_kp
from tsl import mediapipe_holistic as mph

DEFAULTS = {
    "joints": "upper68",
    "frames": 32,
    "use_z": False,
    "motion": True,
    "conf_threshold": 0.5,
}


def feature_cfg(cfg: dict) -> dict:
    """The config keys that decide the input features (stored in checkpoints and ONNX files)."""
    return {k: cfg.get(k, v) for k, v in DEFAULTS.items()}


def num_joints(joints: str) -> int:
    return int(tsl_kp.JOINT_SETS[joints].size)


def hand_columns(joints: str) -> tuple[np.ndarray, np.ndarray]:
    """Column positions of the left and right hand inside a joint set."""
    idx = tsl_kp.JOINT_SETS[joints]
    return tuple(
        np.flatnonzero((idx >= part.start) & (idx < part.stop))
        for part in (mph.LEFT_HAND, mph.RIGHT_HAND)
    )


def feature_dim(cfg: dict) -> int:
    fc = feature_cfg(cfg)
    coords = 3 if fc["use_z"] else 2
    return num_joints(fc["joints"]) * coords * (2 if fc["motion"] else 1) + 2


def temporal_crop(clip: np.ndarray, rng: np.random.Generator, crop: tuple[float, float]) -> np.ndarray:
    """A random window of crop[0]..crop[1] of the clip's length (at least 2 frames)."""
    t = len(clip)
    length = max(2, round(rng.uniform(*crop) * t))
    if length >= t:
        return clip
    start = int(rng.integers(0, t - length + 1))
    return clip[start : start + length]


def to_features(clip: np.ndarray, cfg: dict) -> np.ndarray:
    """Prepared (T, J, 4) -> (T, feature_dim) float32."""
    fc = feature_cfg(cfg)
    clip = np.asarray(clip, np.float32)
    j = num_joints(fc["joints"])
    if clip.ndim != 3 or clip.shape[1:] != (j, 4):
        raise ValueError(f"expected a prepared clip (T, {j}, 4) for joints={fc['joints']}, got {clip.shape}")
    clip = clip.copy()
    low = clip[..., 3] < fc["conf_threshold"]
    clip[low] = 0.0  # x, y, z and conf: tsl_kp.motion() then skips these points too
    coords = 3 if fc["use_z"] else 2
    t = len(clip)
    parts = [clip[..., :coords].reshape(t, -1)]
    if fc["motion"]:
        parts.append(tsl_kp.motion(clip)[..., :coords].reshape(t, -1))
    left, right = hand_columns(fc["joints"])
    seen = clip[..., 3] > 0
    parts.append(np.stack([seen[:, left].any(1), seen[:, right].any(1)], axis=1))
    return np.concatenate(parts, axis=1).astype(np.float32)


def clip_features(prepared: np.ndarray, cfg: dict) -> np.ndarray:
    """Evaluation / demo path: prepared (T, J, 4) -> (frames, feature_dim), no augmentation."""
    fc = feature_cfg(cfg)
    clip = np.asarray(prepared, np.float32)
    if len(clip) != fc["frames"]:
        clip = tsl_kp.resample(clip, fc["frames"])
    return to_features(clip, fc)
