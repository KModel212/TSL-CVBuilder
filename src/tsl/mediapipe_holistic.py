"""MediaPipe Holistic, shared by offline extraction and the live demo.

The real-time model is trained on keypoints from preprocess/extract_mediapipe.py and
then run on keypoints from demo/webcam.py. Both MUST build the landmarker with
make_holistic_landmarker() and convert results with result_to_array(), so the two
cannot drift. Changing any constant here means re-extracting the whole cache.

Setup (fixed):
- mediapipe==1.3.0 (pinned in pyproject.toml), Tasks HolisticLandmarker.
- Model: holistic_landmarker.task (float16, version 1), checked by SHA-256.
- VIDEO running mode, CPU delegate, one new landmarker per clip.
  Offline: timestamp_ms = round(i * 1000 / fps). Live: a monotonic clock in ms.
- MediaPipe's default thresholds, written out explicitly in OPTIONS.
- No face blendshapes, no segmentation masks, no world landmarks.

Per-frame array: (N_POINTS, 4) float32, channels [x, y, z, conf], points in order
pose 33 -> left hand 21 -> right hand 21 -> face 478 (slices POSE, LEFT_HAND,
RIGHT_HAND, FACE). A clip is (T, 553, 4).
- x, y: normalized to the image (0-1 on each axis, so not aspect-correct; the
  manifest records each clip's width and height). z: MediaPipe's relative depth.
- conf: pose = MediaPipe visibility (a probability). Hands and face have no per-point
  score, so conf = 1.0 when that part is detected in the frame, else 0.0.
- A part that is not detected is all zeros (x = y = z = conf = 0).
- Left/right: MediaPipe's labels, i.e. left_hand is the SIGNER's left hand. A
  horizontal flip must swap LEFT_HAND and RIGHT_HAND (and mirror pose/face pairs).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

MEDIAPIPE_VERSION = "1.3.0"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/1/holistic_landmarker.task"
)
MODEL_SHA256 = "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"
MODEL_CACHE_ENV = "TSL_MODEL_CACHE"  # overrides ~/.cache/tsl

N_POSE, N_HAND, N_FACE = 33, 21, 478
POSE = slice(0, N_POSE)
LEFT_HAND = slice(POSE.stop, POSE.stop + N_HAND)
RIGHT_HAND = slice(LEFT_HAND.stop, LEFT_HAND.stop + N_HAND)
FACE = slice(RIGHT_HAND.stop, RIGHT_HAND.stop + N_FACE)
N_POINTS = FACE.stop  # 553
CHANNELS = ("x", "y", "z", "conf")
PARTS = {"pose": POSE, "left_hand": LEFT_HAND, "right_hand": RIGHT_HAND, "face": FACE}

# MediaPipe 1.3.0 defaults, explicit so a library upgrade cannot change them silently.
OPTIONS: dict[str, Any] = {
    "min_face_detection_confidence": 0.5,
    "min_face_suppression_threshold": 0.3,
    "min_face_presence_confidence": 0.5,
    "min_pose_detection_confidence": 0.5,
    "min_pose_suppression_threshold": 0.3,
    "min_pose_presence_confidence": 0.5,
    "min_hand_landmarks_confidence": 0.5,
    "output_face_blendshapes": False,
    "output_pose_segmentation_masks": False,
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path() -> Path:
    """Path to the verified .task model; downloads it once into the cache dir
    (TSL_MODEL_CACHE from the environment or .env, else ~/.cache/tsl)."""
    from tsl import config  # noqa: F401 - loads .env, so TSL_MODEL_CACHE applies

    cache = Path(os.environ.get(MODEL_CACHE_ENV, "~/.cache/tsl")).expanduser()
    path = cache / "holistic_landmarker.task"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=cache, suffix=".part")
        os.close(fd)
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    digest = _sha256(path)
    if digest != MODEL_SHA256:
        raise RuntimeError(
            f"{path} has SHA-256 {digest}, expected {MODEL_SHA256}. Delete it to re-download."
        )
    return path


def make_holistic_landmarker(model: Path | None = None):
    """A new HolisticLandmarker in VIDEO mode on CPU. Use one per clip / live session."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if mp.__version__ != MEDIAPIPE_VERSION:
        raise RuntimeError(f"mediapipe {mp.__version__} installed, need {MEDIAPIPE_VERSION}")
    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(model or model_path()),
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO,
        **OPTIONS,
    )
    return vision.HolisticLandmarker.create_from_options(options)


def _fill(out: np.ndarray, part: slice, landmarks, use_visibility: bool) -> None:
    if not landmarks:
        return  # stays all zeros: not detected
    n = part.stop - part.start
    if len(landmarks) != n:
        raise ValueError(f"expected {n} landmarks, got {len(landmarks)}")
    block = out[part]
    for k, lm in enumerate(landmarks):
        conf = lm.visibility if use_visibility else 1.0
        block[k] = (lm.x, lm.y, lm.z, 0.0 if conf is None else conf)


def result_to_array(result) -> np.ndarray:
    """One HolisticLandmarkerResult -> (N_POINTS, 4) float32 [x, y, z, conf]."""
    out = np.zeros((N_POINTS, len(CHANNELS)), dtype=np.float32)
    _fill(out, POSE, result.pose_landmarks, use_visibility=True)
    _fill(out, LEFT_HAND, result.left_hand_landmarks, use_visibility=False)
    _fill(out, RIGHT_HAND, result.right_hand_landmarks, use_visibility=False)
    _fill(out, FACE, result.face_landmarks, use_visibility=False)
    return out


def detected(clip: np.ndarray) -> dict[str, np.ndarray]:
    """Per-part (T,) bool: was the part detected in each frame of a (T, 553, 4) clip."""
    return {name: (clip[:, part, 3] > 0).any(axis=1) for name, part in PARTS.items()}
