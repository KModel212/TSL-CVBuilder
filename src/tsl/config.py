"""Paths and config loading.

TSL_DATA_ROOT comes from the environment / .env; the data paths below hang off it.
load_config() reads a YAML file from configs/ and merges `key=value` CLI overrides.
The scoring CLI still uses explicit paths; it does not call this config loader.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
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


def crops_dir() -> Path:
    """Upper-body crops: TSL_DATA_ROOT/crops/."""
    return data_root() / "crops"


def checkpoints_dir(run: str) -> Path:
    """One training run's checkpoints: TSL_DATA_ROOT/checkpoints/<run>/."""
    if not run or "/" in run or "\\" in run or run in (".", ".."):
        raise ValueError(f"invalid run name: {run!r}")
    return data_root() / "checkpoints" / run


def logits_dir() -> Path:
    """Exported val/test logits: TSL_DATA_ROOT/logits/."""
    return data_root() / "logits"


def evaluation_dir() -> Path:
    """Score reports and benchmarks: TSL_DATA_ROOT/evaluation/."""
    return data_root() / "evaluation"


def manifest_path() -> Path:
    """The shared evaluation manifest (data/manifests/evaluation-confirmed.json)."""
    from tsl.data import MANIFEST_JSON

    return MANIFEST_JSON


def parse_override(item: str) -> tuple[list[str], object]:
    """`a.b=value` -> (["a", "b"], value); the value is parsed as YAML (3e-4, [bone], true)."""
    key, sep, raw = item.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"override must look like key=value, got {item!r}")
    value = yaml.safe_load(raw) if raw.strip() else ""
    # YAML 1.1 reads 3e-4 as a string; accept it as a float.
    if isinstance(value, str):
        try:
            value = float(value) if any(c in value.lower() for c in ".e") else value
        except ValueError:
            pass
    return key.strip().split("."), value


def load_config(path: str | Path, overrides: list[str] | tuple[str, ...] = ()) -> dict:
    """Load a YAML config and apply `key=value` overrides (dotted keys reach into maps).

    An override must name a key that already exists, so a typo fails loudly.
    """
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(cfg, dict):
        raise TypeError(f"{path}: top level must be a mapping")
    for item in overrides:
        keys, value = parse_override(item)
        node = cfg
        for k in keys[:-1]:
            if not isinstance(node.get(k), dict):
                raise KeyError(f"unknown config key: {'.'.join(keys)}")
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"unknown config key: {'.'.join(keys)}")
        node[keys[-1]] = value
    return cfg
