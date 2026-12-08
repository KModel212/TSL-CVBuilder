"""Shared training helpers: seeding, device choice and resumable checkpoints.

- Checkpointer.save_last() writes <run_dir>/last.pt every epoch (model, optimizer,
  scheduler, epoch, RNG states, extra), atomically, so a killed Colab/Kaggle session
  can resume with Checkpointer.resume().
- Checkpointer.save_best() keeps <run_dir>/best.pt, chosen on a VALIDATION metric
  only. Never select checkpoints on test.
- seed_everything() seeds python, numpy and torch; worker_init() seeds DataLoader
  workers from torch's per-worker seed.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> torch.Generator:
    """Seed python, numpy and torch. Returns a generator for DataLoader shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def worker_init(worker_id: int) -> None:
    """DataLoader worker_init_fn: derive numpy/python seeds from torch's worker seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def pick_device(preferred: str | None = None) -> torch.device:
    """`preferred` if given, else cuda, then Apple mps, then cpu."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Wait for queued work on an accelerator (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _save_atomic(obj: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Checkpointer:
    """last.pt (every epoch, for resume) and best.pt (best validation metric) in run_dir."""

    def __init__(self, run_dir: str | Path, higher_is_better: bool = True) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.higher_is_better = higher_is_better
        self.best_metric: float | None = None
        best = self.best_path
        if best.exists():
            self.best_metric = torch.load(best, map_location="cpu", weights_only=False)["metric"]

    @property
    def last_path(self) -> Path:
        return self.run_dir / "last.pt"

    @property
    def best_path(self) -> Path:
        return self.run_dir / "best.pt"

    def save_last(self, model, optimizer, scheduler, epoch: int, extra: dict | None = None) -> None:
        """Save state after `epoch` (0-based) finished; resume starts at epoch + 1."""
        _save_atomic(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "epoch": epoch,
                "best_metric": self.best_metric,
                "rng": _rng_state(),
                "extra": extra or {},
            },
            self.last_path,
        )

    def resume(self, model, optimizer, scheduler) -> tuple[int, dict]:
        """Load last.pt if it exists. Returns (start_epoch, extra); (0, {}) on a fresh run.

        Loaded on CPU (RNG states must stay there); load_state_dict copies weights and
        optimizer state to the model's device. Build the optimizer after model.to(device).
        """
        if not self.last_path.exists():
            return 0, {}
        state = torch.load(self.last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state["scheduler"] is not None:
            scheduler.load_state_dict(state["scheduler"])
        self.best_metric = state["best_metric"]
        _set_rng_state(state["rng"])
        return state["epoch"] + 1, state["extra"]

    def is_better(self, metric: float) -> bool:
        if self.best_metric is None:
            return True
        return metric > self.best_metric if self.higher_is_better else metric < self.best_metric

    def save_best(self, model, metric: float, extra: dict | None = None) -> bool:
        """Save best.pt if `metric` (a VALIDATION metric) improved. Returns True if saved."""
        if not self.is_better(metric):
            return False
        self.best_metric = float(metric)
        _save_atomic(
            {"model": model.state_dict(), "metric": self.best_metric, "extra": extra or {}},
            self.best_path,
        )
        return True
