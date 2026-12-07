"""Keypoints -> model input for Pipeline C. Used by training AND the web demo, so both
apply exactly the same steps (proposal 6: normalise, add motion, flatten).

Input: raw MediaPipe keypoints (T, 75, 4) = x, y, z, confidence, layout from web/keypoints.py:
    0-32 pose, 33-53 left hand (signer's own left), 54-74 right hand; missing points all zeros.
x and y are fractions of the image width and height, so the frame aspect ratio (width / height)
is needed to get true shapes: TSL-ONE-S clips are portrait, the webcam is landscape.

Steps:
    1. sample `frames` frame indices (evenly; training adds a random temporal crop)
    2. normalise: x, z times aspect -> centre on the shoulder midpoint -> divide by shoulder width;
       points below `conf_threshold` become invalid (zeros)
    3. (training only) augment, see dataset.py
    4. features per frame: positions + motion (frame difference) of the selected points,
       plus one presence flag per hand; flattened to (frames, feature_dim)
"""

from __future__ import annotations

import numpy as np

NUM_POINTS = 75
L_SHOULDER, R_SHOULDER = 11, 12
LEFT_HAND = list(range(33, 54))
RIGHT_HAND = list(range(54, 75))
POINT_SETS = {
    "upper": list(range(25)) + LEFT_HAND + RIGHT_HAND,  # pose without legs (25-32) + hands
    "all": list(range(NUM_POINTS)),
}
DEFAULTS = {
    "frames": 32,
    "points": "upper",
    "use_z": False,
    "motion": True,
    "conf_threshold": 0.5,
}
FALLBACK_SCALE = 0.3  # shoulder width (x * aspect units) when no frame shows both shoulders


def feature_cfg(cfg: dict) -> dict:
    """The config keys that decide the input features (stored in checkpoints and ONNX files)."""
    return {k: cfg.get(k, v) for k, v in DEFAULTS.items()}


def feature_dim(cfg: dict) -> int:
    fc = feature_cfg(cfg)
    coords = 3 if fc["use_z"] else 2
    per_point = coords * (2 if fc["motion"] else 1)
    return len(POINT_SETS[fc["points"]]) * per_point + 2


def sample_indices(
    n: int, frames: int, rng: np.random.Generator | None = None, crop: tuple[float, float] = (0.8, 1.0)
) -> np.ndarray:
    """`frames` indices spread evenly over n frames (repeats when n < frames).

    With rng (training): first take a random window of crop[0]..crop[1] of the clip.
    Without rng it matches web/app.py's sampling, so an already-sampled demo clip is unchanged.
    """
    start, end = 0.0, float(n - 1)
    if rng is not None and n > 1:
        length = rng.uniform(*crop) * (n - 1)
        start = rng.uniform(0, (n - 1) - length)
        end = start + length
    return np.linspace(start, end, frames).round().astype(int)


def _fill_nearest(values: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Replace rows where ok is False with the nearest row where ok is True."""
    good = np.flatnonzero(ok)
    if len(good) == 0 or len(good) == len(ok):
        return values
    pos = np.searchsorted(good, np.arange(len(ok)))
    left = good[np.clip(pos - 1, 0, len(good) - 1)]
    right = good[np.clip(pos, 0, len(good) - 1)]
    idx = np.arange(len(ok))
    nearest = np.where(np.abs(idx - left) <= np.abs(right - idx), left, right)
    return values[nearest]


def normalize(
    kp: np.ndarray, aspect: float = 1.0, conf_threshold: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Raw (T, 75, 4) -> (positions (T, 75, 3), valid (T, 75) bool).

    Positions are in shoulder widths, origin at the shoulder midpoint, y down.
    Invalid points (low confidence or missing) are set to 0.
    """
    kp = np.asarray(kp, np.float32)
    if kp.ndim != 3 or kp.shape[1:] != (NUM_POINTS, 4):
        raise ValueError(f"expected keypoints (T, {NUM_POINTS}, 4), got {kp.shape}")
    pts = kp[..., :3] * np.array([aspect, 1.0, aspect], np.float32)
    valid = kp[..., 3] >= conf_threshold

    sh_ok = valid[:, L_SHOULDER] & valid[:, R_SHOULDER]
    left, right = pts[:, L_SHOULDER], pts[:, R_SHOULDER]
    center = (left + right) / 2
    width = np.linalg.norm((left - right)[:, :2], axis=1)
    sh_ok &= width > 1e-4
    if sh_ok.any():
        center = _fill_nearest(center, sh_ok)
        width = _fill_nearest(width, sh_ok)
    else:  # no shoulders anywhere: keep positions roughly in range
        center = np.tile(np.array([0.5 * aspect, 0.5, 0.0], np.float32), (len(kp), 1))
        width = np.full(len(kp), FALLBACK_SCALE * aspect, np.float32)

    pts = (pts - center[:, None, :]) / width[:, None, None]
    pts[~valid] = 0.0
    return pts.astype(np.float32), valid


def to_features(pts: np.ndarray, valid: np.ndarray, cfg: dict) -> np.ndarray:
    """Normalised positions (T, 75, 3) + valid (T, 75) -> (T, feature_dim) float32."""
    fc = feature_cfg(cfg)
    sel = POINT_SETS[fc["points"]]
    p = pts[:, sel, : (3 if fc["use_z"] else 2)]
    v = valid[:, sel]
    parts = [p]
    if fc["motion"]:
        m = np.zeros_like(p)
        m[1:] = p[1:] - p[:-1]
        both = np.zeros_like(v)
        both[1:] = v[1:] & v[:-1]
        m[~both] = 0.0
        parts.append(m)
    t = len(pts)
    flat = np.concatenate([x.reshape(t, -1) for x in parts], axis=1)
    hands = np.stack([valid[:, LEFT_HAND].any(1), valid[:, RIGHT_HAND].any(1)], axis=1)
    return np.concatenate([flat, hands.astype(np.float32)], axis=1).astype(np.float32)


def clip_features(kp: np.ndarray, cfg: dict, aspect: float = 1.0) -> np.ndarray:
    """Evaluation / demo path: raw (T, 75, 4) -> (frames, feature_dim), no augmentation."""
    fc = feature_cfg(cfg)
    kp = np.asarray(kp, np.float32)
    idx = sample_indices(len(kp), fc["frames"])
    pts, valid = normalize(kp[idx], aspect, fc["conf_threshold"])
    return to_features(pts, valid, fc)
