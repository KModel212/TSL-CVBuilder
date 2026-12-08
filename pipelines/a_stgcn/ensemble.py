"""Pipeline A: choose stream weights on VALIDATION for one seed.

    python -m pipelines.a_stgcn.ensemble --config configs/a_stgcn.yaml --seed 0

Reads each stream run's val_logits.npy (written by train.py), grid-searches weights
(multiples of ensemble_step, summing to 1) for the weighted average of the streams'
softmax scores, and writes <runs-root>/<run_name>_ensemble_seed<seed>/weights.json.
Ties keep the earlier grid point; the grid starts from the most even weights.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from tsl import config as tsl_config
from tsl import data as tsl_data
from tsl.metrics import metrics

from .train import run_name

EPS = 1e-12


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def combine(logits: list[np.ndarray], weights) -> np.ndarray:
    """log(sum_i w_i softmax(logits_i)): finite ensemble 'logits' for export/scoring."""
    if len(logits) != len(weights):
        raise ValueError("one weight per stream")
    p = sum(w * softmax(np.asarray(z, np.float64)) for z, w in zip(logits, weights))
    return np.log(np.maximum(p, EPS))


def weight_grid(n: int, step: float) -> list[tuple[float, ...]]:
    """All n-tuples of multiples of `step` that sum to 1, most even first."""
    k = round(1 / step)
    if not np.isclose(k * step, 1):
        raise ValueError("ensemble_step must divide 1")
    grid = [tuple(c / k for c in combo)
            for combo in itertools.product(range(k + 1), repeat=n) if sum(combo) == k]
    return sorted(grid, key=lambda w: (np.var(w), tuple(-x for x in w)))


def search(logits: list[np.ndarray], labels: np.ndarray, step: float) -> tuple[tuple, dict]:
    """Best (weights, metrics) by validation top-1, then top-5."""
    best = None
    for w in weight_grid(len(logits), step):
        m = metrics(combine(logits, w), labels)
        key = (m["top1_correct"], m["top5_correct"])
        if best is None or key > best[0]:
            best = (key, w, m)
    return best[1], best[2]


def load_stream(run_dir: Path) -> tuple[np.ndarray, list[str], list[str]]:
    return (np.load(run_dir / "val_logits.npy"),
            json.loads((run_dir / "val_video_ids.json").read_text()),
            json.loads((run_dir / "classes.json").read_text()))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/a_stgcn.yaml")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--streams", nargs="+", default=None, help="default: config streams")
    p.add_argument("--runs-root", type=Path, default=None,
                   help="folder holding the run folders (default: TSL_DATA_ROOT/checkpoints)")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args(argv)
    cfg = tsl_config.load_config(args.config, args.overrides)
    streams = args.streams or cfg["streams"]
    root = args.runs_root or tsl_config.data_root() / "checkpoints"

    loaded = [load_stream(root / run_name(cfg, s, args.seed)) for s in streams]
    ids, classes = loaded[0][1], loaded[0][2]
    if any(v != ids or c != classes for _, v, c in loaded):
        raise ValueError("streams disagree on validation clip order or classes")
    if classes != list(tsl_data.classes()):
        raise ValueError("stream classes do not match tsl.data.classes()")
    label = {c.video_id: c.label for c in tsl_data.load_split("val")}
    labels = np.array([label[v] for v in ids])
    logits = [z for z, _, _ in loaded]

    per_stream = {s: metrics(z, labels) for s, z in zip(streams, logits)}
    weights, m = search(logits, labels, cfg.get("ensemble_step", 0.1))
    out_dir = root / f"{cfg['run_name']}_ensemble_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"seed": args.seed, "streams": streams, "weights": list(weights),
              "chosen_on": "val", "val": m, "val_per_stream": per_stream}
    (out_dir / "weights.json").write_text(json.dumps(result, indent=1))
    for s in streams:
        print(f"[A] {s:13s} val top1 {per_stream[s]['top1_pct']:.2f}")
    print(f"[A] ensemble weights {dict(zip(streams, weights))} "
          f"val top1 {m['top1_pct']:.2f} top5 {m['top5_pct']:.2f} -> {out_dir / 'weights.json'}")


if __name__ == "__main__":
    main()
