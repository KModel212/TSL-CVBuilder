"""Live-stream wrapper around the shared MediaPipe setup, plus upper-body cropping.

The extractor settings, model file and point layout live in tsl.mediapipe_holistic, which
offline extraction uses too. Keypoints here are its (553, 4) [x, y, z, confidence] layout.
Never mirror frames before extraction: left_hand is the signer's own left hand.
"""

from __future__ import annotations

import threading

import numpy as np
from PIL import Image

from tsl import mediapipe_holistic as mph

# MediaPipe pose indices used for the upper-body crop (pose points come first)
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24

_download_lock = threading.Lock()


def mediapipe_available() -> bool:
    try:
        import mediapipe  # noqa: F401
    except ImportError:
        return False
    return True


class HolisticExtractor:
    """Stateful per-stream extractor (VIDEO mode tracks across frames): one per webcam
    connection. Not thread-safe: call it from one thread at a time."""

    def __init__(self) -> None:
        import mediapipe as mp

        with _download_lock:
            model = mph.model_path()
        self._mp = mp
        self._landmarker = mph.make_holistic_landmarker(model)
        self._last_ts = -1

    def __call__(self, rgb: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """rgb: uint8 (H, W, 3). Returns float32 (553, 4)."""
        ts = max(int(timestamp_ms), self._last_ts + 1)  # VIDEO mode needs increasing timestamps
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(rgb))
        return mph.result_to_array(self._landmarker.detect_for_video(image, ts))

    def close(self) -> None:
        self._landmarker.close()


def detected(kp: np.ndarray, min_conf: float = 0.5) -> dict[str, bool]:
    """Which parts were found in one frame of keypoints (553, 4)."""
    return {
        "pose": bool((kp[[L_SHOULDER, R_SHOULDER], 3] >= min_conf).all()),
        "left": bool(kp[mph.LEFT_HAND, 3].max() > 0),
        "right": bool(kp[mph.RIGHT_HAND, 3].max() > 0),
    }


N_SKELETON_POSE = 25  # pose points 0-24: face, arms and torso down to the hips


def skeleton(kp: np.ndarray, min_conf: float = 0.5) -> dict[str, list | None]:
    """Compact, JSON-ready landmarks of one frame (553, 4) for drawing over the webcam.

    Normalised [x, y] in the unmirrored frame (left = the signer's own left hand). Pose points
    below min_conf are None; a hand that was not found is None. The face mesh is left out.
    """

    def xy(points: np.ndarray) -> list[list[float]]:
        return [[round(float(x), 4), round(float(y), 4)] for x, y in points[:, :2]]

    pose = kp[mph.POSE][:N_SKELETON_POSE]
    out: dict[str, list | None] = {
        "pose": [p if c >= min_conf else None for p, c in zip(xy(pose), pose[:, 3])]
    }
    for name, part in (("left", mph.LEFT_HAND), ("right", mph.RIGHT_HAND)):
        hand = kp[part]
        out[name] = xy(hand) if hand[:, 3].max() > 0 else None
    return out


def upper_body_box(
    kps: np.ndarray, width: int, height: int, min_conf: float = 0.5
) -> tuple[int, int, int, int] | None:
    """Square box (x0, y0, x1, y1) in pixels around head, shoulders, hips and arm reach.

    kps: (T, 553, 4) or (553, 4). Uses the median over frames so the box is steady for the
    whole clip. Returns None when the shoulders are not visible.
    """
    kps = kps.reshape(-1, mph.N_POINTS, 4)
    sh = kps[:, [L_SHOULDER, R_SHOULDER]]
    ok = (sh[..., 3] >= min_conf).all(axis=1)
    if not ok.any():
        return None
    px = np.array([width, height], np.float32)
    shoulders = np.median(sh[ok][..., :2], axis=0) * px  # (2, 2) pixels
    hips_raw = kps[ok][:, [L_HIP, R_HIP]]
    hips_ok = (hips_raw[..., 3] >= min_conf).all(axis=1)

    sw = float(np.linalg.norm(shoulders[0] - shoulders[1]))
    if sw < 1:
        return None
    cx = float(shoulders[:, 0].mean())
    sy = float(shoulders[:, 1].mean())
    hip_y = float(np.median(hips_raw[hips_ok][..., 1]) * height) if hips_ok.any() else sy + 1.6 * sw
    top = sy - 1.3 * sw  # include the head and face
    bottom = hip_y + 0.2 * sw
    side = max(bottom - top, 2.6 * sw)  # wide enough for hands out to the side
    cy = (top + bottom) / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    return x0, y0, x0 + int(round(side)), y0 + int(round(side))


def crop_resize(rgb: np.ndarray, box: tuple[int, int, int, int] | None, size: int) -> np.ndarray:
    """Crop (padding with black outside the frame) and resize to (size, size, 3).
    With no box, falls back to a centre square crop."""
    h, w = rgb.shape[:2]
    if box is None:
        s = min(h, w)
        box = ((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)
    img = Image.fromarray(rgb).crop(box)  # PIL pads out-of-bounds areas with black
    return np.asarray(img.resize((size, size), Image.BILINEAR))
