"""Helpers for Pipeline C that src/tsl does not have yet: config overrides, seeding and
RNG state for resume, a quick timing helper, checkpoint paths.

Data, split order, keypoint preparation, logits and scoring come from src/tsl
(tsl.config, tsl.data, tsl.keypoints, tsl.logits, tsl.metrics).
"""

from __future__ import annotations

import os
import platform
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- paths


def checkpoint_dir(root: Path, run_name: str) -> Path:
    return root / "checkpoints" / run_name


def logits_dir(root: Path, run_name: str) -> Path:
    """tsl.logits.export_logits refuses to overwrite, so each run gets its own folder."""
    return root / "logits" / run_name


# ---------------------------------------------------------------- config


def _parse_value(text: str) -> Any:
    return yaml.safe_load(text)


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    """Read a YAML config and apply `key=value` overrides (`a.b=1` sets a nested key)."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for item in overrides or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got '{item}'")
        key, value = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(value)
    return cfg


# ---------------------------------------------------------------- seeding


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def rng_state() -> dict:
    import torch

    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# ---------------------------------------------------------------- timing


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def hardware() -> str:
    cpu = platform.processor() or platform.machine()
    return f"{platform.system()} {cpu} ({os.cpu_count()} cores)"


def benchmark_ms(fn: Callable[[], Any], warmup: int = 10, n: int = 100) -> float:
    """Quick mean ms per call (development only; reported numbers come from benchmark.py)."""
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) * 1000 / n
