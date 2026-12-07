"""MediaPipe Holistic keypoint extraction and upper-body cropping.

This module is the single source of the extractor settings: preprocess/extract_mediapipe.py
and preprocess/crop_upper_body.py should import from here, so training data and the live
demo use the same model file, thresholds and point layout (proposal 3.3 and 6).

MediaPipe >= 0.10.30 no longer has the old ``solutions.holistic`` API (and its
``model_complexity`` option). The Tasks API ``HolisticLandmarker`` is used instead; the
settings that must match between extraction and the demo are the model file and the
confidence thresholds below.

Point layout, 75 points, each (x, y, z, confidence):
    0-32   pose (33), confidence = MediaPipe visibility
    33-53  left hand (21)    signer's own left hand. Never mirror frames before extraction.
    54-74  right hand (21)   hands have no per-point score: 1.0 if the hand is detected, else 0.0
x, y are normalised to the image width / height (0..1); missing points are all zeros.
"""

from __future__ import annotations

import os
import threading
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

NUM_POSE, NUM_HAND = 33, 21
NUM_POINTS = NUM_POSE + 2 * NUM_HAND  # 75
POSE = slice(0, NUM_POSE)
LEFT_HAND = slice(NUM_POSE, NUM_POSE + NUM_HAND)
RIGHT_HAND = slice(NUM_POSE + NUM_HAND, NUM_POINTS)

# MediaPipe pose indices used for the upper-body crop
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
MODEL_PATH = Path(
    os.environ.get("TSL_MP_MODEL") or ROOT / "checkpoints" / "mediapipe" / "holistic_landmarker.task"
)

# Must be identical in preprocessing and the demo.
SETTINGS = {
    "min_pose_detection_confidence": 0.5,
    "min_pose_presence_confidence": 0.5,
    "min_hand_landmarks_confidence": 0.5,
    "min_face_detection_confidence": 0.5,
}

_download_lock = threading.Lock()


def mediapipe_available() -> bool:
    try:
        import mediapipe  # noqa: F401
    except ImportError:
        return False
    return True


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Download the holistic model file once, if it is not there yet."""
    with _download_lock:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, tmp)
            tmp.rename(path)
    return path


def _to_array(landmarks, n: int, use_visibility: bool) -> np.ndarray:
    out = np.zeros((n, 4), np.float32)
    if not landmarks:
        return out
    for i, lm in enumerate(landmarks[:n]):
        conf = (lm.visibility or 0.0) if use_visibility else 1.0
        out[i] = (lm.x, lm.y, lm.z, conf)
    return out


class HolisticExtractor:
    """Stateful per-stream extractor (VIDEO mode tracks across frames): one per webcam
    connection or per video clip. Not thread-safe: call it from one thread at a time."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        options = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.VIDEO,
            **SETTINGS,
        )
        self._mp_image = __import__("mediapipe").Image
        self._mp_format = __import__("mediapipe").ImageFormat.SRGB
        self._landmarker = vision.HolisticLandmarker.create_from_options(options)
        self._last_ts = -1

    def __call__(self, rgb: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """rgb: uint8 (H, W, 3). Returns float32 (75, 4)."""
        ts = max(int(timestamp_ms), self._last_ts + 1)  # VIDEO mode needs increasing timestamps
        self._last_ts = ts
        image = self._mp_image(image_format=self._mp_format, data=np.ascontiguousarray(rgb))
        res = self._landmarker.detect_for_video(image, ts)
        return np.concatenate(
            [
                _to_array(res.pose_landmarks, NUM_POSE, use_visibility=True),
                _to_array(res.left_hand_landmarks, NUM_HAND, use_visibility=False),
                _to_array(res.right_hand_landmarks, NUM_HAND, use_visibility=False),
            ]
        )

    def close(self) -> None:
        self._landmarker.close()


def detected(kp: np.ndarray, min_conf: float = 0.5) -> dict[str, bool]:
    """Which parts were found in one frame of keypoints (75, 4)."""
    return {
        "pose": bool((kp[[L_SHOULDER, R_SHOULDER], 3] >= min_conf).all()),
        "left": bool(kp[LEFT_HAND, 3].max() > 0),
        "right": bool(kp[RIGHT_HAND, 3].max() > 0),
    }


def upper_body_box(
    kps: np.ndarray, width: int, height: int, min_conf: float = 0.5
) -> tuple[int, int, int, int] | None:
    """Square box (x0, y0, x1, y1) in pixels around head, shoulders, hips and arm reach.

    kps: (T, 75, 4) or (75, 4). Uses the median over frames so the box is steady for the
    whole clip. Returns None when the shoulders are not visible.
    """
    kps = kps.reshape(-1, NUM_POINTS, 4)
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
