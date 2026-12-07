"""Paths and config loading.

Implemented: TSL_DATA_ROOT from the environment / .env, and the data paths below.
The scoring CLI still uses explicit paths; it does not call this config loader.

TODO:
- Expose crops/, checkpoints/<run>/, logits/.
- Load a YAML config from configs/ and merge CLI overrides.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def data_root() -> Path:
    """TSL_DATA_ROOT, from the environment or .env. Raises if unset."""
    root = os.environ.get("TSL_DATA_ROOT")
    if not root:
        raise RuntimeError(
            "TSL_DATA_ROOT is not set: copy .env.example to .env and set it."
        )
    return Path(root).expanduser()


def raw_dir() -> Path:
    """Original MP4s: TSL_DATA_ROOT/raw/."""
    return data_root() / "raw"


def keypoints_dir() -> Path:
    """MediaPipe Holistic cache: TSL_KEYPOINTS_DIR if set (e.g. a local copy on Colab),
    else TSL_DATA_ROOT/keypoints/mediapipe/."""
    override = os.environ.get("TSL_KEYPOINTS_DIR")
    if override:
        return Path(override).expanduser()
    return data_root() / "keypoints" / "mediapipe"
