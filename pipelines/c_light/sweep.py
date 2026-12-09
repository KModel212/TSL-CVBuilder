"""Pipeline C speed vs accuracy sweep on CPU (TASKS.md: "Tune speed vs accuracy on CPU").

    python -m pipelines.c_light.sweep train   [--only NAME ...] [--seeds 1 2]
    python -m pipelines.c_light.sweep collect [--hardware "..."]

train:   runs pipelines.c_light.train once per GRID entry (one setting changed from
         configs/c_light.yaml), each with its own run_name. Finished runs are skipped and
         unfinished ones resume, so the command can be re-run after an interruption.
         --seeds N ... repeats the chosen entries as <name>_s<N> with seed=N.
collect: for every sweep/baseline checkpoint: val top-1 (stored in best.pt), parameters, and
         batch-1 CPU ms/clip in ONNX Runtime and PyTorch on real val clips (median over
         clips; loading and features outside the timer). Writes
         TSL_DATA_ROOT/sweeps/c_light/results.csv and prints Markdown tables.

Validation only: no test logits, nothing written to results/runs.csv. These are development
timings; the reported latency comes from pipelines.c_light.benchmark on the final model.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch

from .common import ROOT, benchmark_ms, checkpoint_dir, count_params, hardware, load_config

BASE_CONFIG = ROOT / "configs" / "c_light.yaml"
# The sweep's starting point (configs/c_light.yaml as of 2026-12-08, before it chose frames=48).
# Every GRID entry applies these first, so its results stay valid after the YAML moves on.
SWEEP_BASE = ["frames=32"]

# (run_name, overrides of the sweep's starting point). The first two are the existing baselines.
GRID: list[tuple[str, list[str]]] = [
    ("c_light_cnn", []),
    ("c_light_gru", ["model=gru"]),
    ("c_sweep_e96", ["embed_dim=96"]),
    ("c_sweep_e128", ["embed_dim=128"]),
    ("c_sweep_e256", ["embed_dim=256"]),
    ("c_sweep_b2", ["blocks=2"]),
    ("c_sweep_b4", ["blocks=4"]),
    ("c_sweep_k3", ["kernel=3"]),
    ("c_sweep_k7", ["kernel=7"]),
    ("c_sweep_f24", ["frames=24"]),
    ("c_sweep_f48", ["frames=48"]),
    ("c_sweep_mp75", ["joints=mp75"]),
    ("c_sweep_gru_small", ["model=gru", "gru.hidden=128", "gru.layers=1"]),
    # round 2: frames=48 was the only change above +1 pt; kernel=3 was the next best
    ("c_sweep_f48_k3", ["frames=48", "kernel=3"]),
]

FIELDS = ["run", "changed", "seed", "params", "val_top1_pct", "best_epoch", "onnx_ms", "torch_ms", "hardware"]
IGNORED = {"run_name", "seed"}  # not a model or input setting


def run_cfg(overrides: list[str], run_name: str, seed: int | None = None) -> list[str]:
    sets = [*SWEEP_BASE, *overrides, f"run_name={run_name}"]
    return sets + ([f"seed={seed}"] if seed is not None else [])


def expand(grid: list[tuple[str, list[str]]], only: Iterable[str] | None, seeds: Iterable[int] | None):
    """(run_name, --set list) for the chosen entries, as <name>_s<N> copies when seeds are given."""
    chosen = [(n, o) for n, o in grid if not only or n in set(only)]
    if only and len(chosen) != len(set(only)):
        missing = set(only) - {n for n, _ in chosen}
        raise SystemExit(f"not in GRID: {', '.join(sorted(missing))}")
    if not seeds:
        return [(n, run_cfg(o, n)) for n, o in chosen]
    return [(f"{n}_s{s}", run_cfg(o, f"{n}_s{s}", s)) for n, o in chosen for s in seeds]


def finished(ckpt: Path) -> bool:
    last = ckpt / "last.pt"
    if not last.exists():
        return False
    state = torch.load(last, map_location="cpu", weights_only=False)
    return state["epoch"] + 1 >= int(state["cfg"]["epochs"])


def train(runs, root: Path, log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    for name, sets in runs:
        if finished(checkpoint_dir(root, name)):
            print(f"[sweep] {name}: done, skipped")
            continue
        cmd = [sys.executable, "-u", "-m", "pipelines.c_light.train", "--config", str(BASE_CONFIG), "--set", *sets]
        log = log_dir / f"{name}.log"
        print(f"[sweep] {name}: training ({' '.join(sets)}), log {log}", flush=True)
        with open(log, "a", encoding="utf-8") as f:
            code = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if code:
            raise SystemExit(f"[sweep] {name} failed (exit {code}); see {log}")
        tail = [line for line in log.read_text(encoding="utf-8").splitlines() if "best epoch" in line]
        print(f"[sweep] {name}: {tail[-1].strip() if tail else 'finished'}", flush=True)


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def changed(cfg: dict, base: dict) -> str:
    """The settings that differ from the base config, e.g. 'embed_dim=128' ('baseline' if none)."""
    a, b = _flat(cfg), _flat(base)
    # nested keys of the other model (gru.* on cnn1d) do not matter unless that model is used
    diff = [f"{k}={a.get(k)}" for k in sorted(set(a) | set(b))
            if k not in IGNORED and a.get(k) != b.get(k)
            and not (k.startswith("gru.") and a.get("model", "cnn1d") != "gru")]
    return " ".join(diff) or "baseline"


def time_model(model: torch.nn.Module, onnx_path: Path | None, inputs: list[np.ndarray]) -> tuple[float | None, float]:
    """Median batch-1 ms/clip over the given (1, frames, F) inputs: (onnx, torch)."""
    torch_ms = []
    with torch.no_grad():
        for x in inputs:
            t = torch.from_numpy(x)
            torch_ms.append(benchmark_ms(lambda: model(t)))
    onnx_ms = None
    if onnx_path is not None:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        onnx_ms = float(np.median([benchmark_ms(lambda: sess.run(None, {"x": x})) for x in inputs]))
    return onnx_ms, float(np.median(torch_ms))


def measure(best: Path, val_arrays: Callable[[str], list[np.ndarray]], base: dict, hw: str,
            onnx: bool = True) -> dict:
    """One results.csv row for a best.pt. val_arrays(joints) gives prepared val clips."""
    from .export_onnx import export, load_checkpoint
    from .features import clip_features

    model, state = load_checkpoint(best)
    onnx_path = None
    if onnx:
        onnx_path = best.with_suffix(".onnx")
        if not onnx_path.exists():
            export(model, state, onnx_path)
    inputs = [clip_features(a, state["features"])[None] for a in val_arrays(state["features"]["joints"])]
    onnx_ms, torch_ms = time_model(model, onnx_path, inputs)
    cfg = state["cfg"]
    return {
        "run": best.parent.name,
        "changed": changed(cfg, base),
        "seed": int(cfg.get("seed", 0)),
        "params": count_params(model),
        "val_top1_pct": round(100 * float(state["val_top1"]), 2),
        "best_epoch": int(state["epoch"]) + 1,
        "onnx_ms": None if onnx_ms is None else round(onnx_ms, 3),
        "torch_ms": round(torch_ms, 3),
        "hardware": hw,
    }


def sweep_checkpoints(root: Path, grid=GRID) -> list[Path]:
    names = {n for n, _ in grid}
    pattern = re.compile(r"^(.*?)(_s\d+)?$")
    out = []
    for best in sorted((root / "checkpoints").glob("*/best.pt")):
        name = best.parent.name
        if name.startswith("c_sweep_") or pattern.match(name).group(1) in names:
            out.append(best)
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def markdown(rows: list[dict]) -> str:
    """Per-run table, then a per-config table (mean and range over seeds) when seeds repeat."""
    fmt = lambda v: "-" if v is None else f"{v}"
    lines = ["| Run | Changed | Params | Val top-1 % | Best epoch | ONNX ms | torch ms |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["val_top1_pct"]):
        lines.append(f"| {r['run']} | {r['changed']} | {r['params']:,} | {r['val_top1_pct']:.2f} | "
                     f"{r['best_epoch']} | {fmt(r['onnx_ms'])} | {r['torch_ms']} |")
    groups = defaultdict(list)
    for r in rows:
        groups[re.sub(r"_s\d+$", "", r["run"])].append(r)
    if any(len(g) > 1 for g in groups.values()):
        lines += ["", "| Config | Seeds | Val top-1 % mean (min-max) | Params | ONNX ms |", "|---|---|---|---|---|"]
        for name, g in sorted(groups.items(), key=lambda kv: -np.mean([r["val_top1_pct"] for r in kv[1]])):
            v = [r["val_top1_pct"] for r in g]
            ms = [r["onnx_ms"] for r in g if r["onnx_ms"] is not None]
            lines.append(f"| {name} | {len(g)} | {np.mean(v):.2f} ({min(v):.2f}-{max(v):.2f}) | "
                         f"{g[0]['params']:,} | {fmt(round(float(np.median(ms)), 3) if ms else None)} |")
    return "\n".join(lines)


def collect(root: Path, out: Path, hw: str, n_clips: int = 20) -> list[dict]:
    from tsl.keypoints import load_split_keypoints

    cache: dict[str, list[np.ndarray]] = {}

    def val_arrays(joints: str) -> list[np.ndarray]:
        if joints not in cache:
            _, arrays = load_split_keypoints("val", joints)
            idx = np.linspace(0, len(arrays) - 1, n_clips, dtype=int)
            cache[joints] = [arrays[i] for i in idx]
        return cache[joints]

    base = load_config(BASE_CONFIG, SWEEP_BASE)
    rows = []
    for best in sweep_checkpoints(root):
        rows.append(measure(best, val_arrays, base, hw))
        print(f"[sweep] {rows[-1]['run']}: val {rows[-1]['val_top1_pct']:.2f}%  "
              f"onnx {rows[-1]['onnx_ms']} ms  torch {rows[-1]['torch_ms']} ms", flush=True)
    write_csv(rows, out)
    print(f"\nwrote {out}\n\n{markdown(rows)}")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["train", "collect"])
    p.add_argument("--only", nargs="*", help="GRID run names (default: all)")
    p.add_argument("--seeds", nargs="*", type=int, help="train: repeat the chosen runs with these seeds")
    p.add_argument("--hardware", default=hardware(), help="collect: describe this machine")
    args = p.parse_args()

    from tsl import config

    root = config.data_root()
    out_dir = root / "sweeps" / "c_light"
    if args.step == "train":
        train(expand(GRID, args.only, args.seeds), root, out_dir / "logs")
    else:
        collect(root, out_dir / "results.csv", args.hardware)


if __name__ == "__main__":
    main()
