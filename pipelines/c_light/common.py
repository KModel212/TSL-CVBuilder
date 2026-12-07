"""Shared helpers for Pipeline C: paths, config, seeding, metrics, logits, results log.

Temporary home: these belong in src/tsl/ (config.py, metrics.py, logits.py, results.py,
training.py). They live here so Pipeline C can run before the shared code is reviewed.
Move them to src/tsl/ in a reviewed PR once the team agrees on the interface.
"""

from __future__ import annotations

import csv
import os
import platform
import random
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATASET_JSON = ROOT / "tsl_one_s_dataset.json"
RESULTS_CSV = ROOT / "results" / "runs.csv"


# ---------------------------------------------------------------- paths


def data_root(override: str | os.PathLike | None = None) -> Path:
    """TSL_DATA_ROOT from the argument, the environment, or .env at the repo root."""
    if override:
        return Path(override).expanduser()
    if not os.environ.get("TSL_DATA_ROOT"):
        try:
            from dotenv import load_dotenv

            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
    value = os.environ.get("TSL_DATA_ROOT")
    if not value:
        raise SystemExit("TSL_DATA_ROOT is not set: copy .env.example to .env or pass --data-root")
    return Path(value).expanduser()


def keypoint_dir(root: Path) -> Path:
    return root / "keypoints" / "mediapipe"


def checkpoint_dir(root: Path, run_name: str) -> Path:
    return root / "checkpoints" / run_name


def logits_path(root: Path, split: str, owner: str, seed: int) -> Path:
    return root / "logits" / f"c_{owner}_seed{seed}_{split}_logits.npy"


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


# ---------------------------------------------------------------- metrics (proposal 3.4)


def topk_accuracy(logits: np.ndarray, labels: np.ndarray, k: int) -> float:
    top = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean(np.any(top == labels[:, None], axis=1)))


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def hardware() -> str:
    cpu = platform.processor() or platform.machine()
    return f"{platform.system()} {cpu} ({os.cpu_count()} cores)"


def benchmark_ms(fn: Callable[[], Any], warmup: int = 10, n: int = 100) -> float:
    """Mean ms per call, batch size 1, after warm-up (proposal 3.4)."""
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) * 1000 / n


# ---------------------------------------------------------------- outputs


def save_logits(root: Path, split: str, logits: np.ndarray, owner: str, seed: int) -> Path:
    """Logits in split order (see split.py) for fusion."""
    path = logits_path(root, split, owner, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, logits.astype(np.float32))
    return path


def append_result(row: dict) -> None:
    """Add one row to results/runs.csv; columns follow the file's header."""
    with open(RESULTS_CSV, encoding="utf-8") as f:
        header = next(csv.reader(f))
    unknown = set(row) - set(header)
    if unknown:
        raise ValueError(f"Unknown results columns: {sorted(unknown)}")
    row = {"date": date.today().isoformat(), **row}
    with open(RESULTS_CSV, "a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=header).writerow(row)
