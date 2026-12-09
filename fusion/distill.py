"""Distil Pipeline A into the Pipeline C student: validation sweep driver.

    python -m fusion.distill train   [--alpha 0.5 0.7 0.9] [--temperature 2] [--seeds 0 1 2]
    python -m fusion.distill collect

train:   trains c_light_v2 (configs/c_light.yaml, unchanged) as the student, once per
         alpha x temperature x seed, with the teacher from fusion.distill_teacher and run
         names ckd_a<alpha>_t<T>_s<seed>. Reuses pipelines.c_light.sweep.train, so finished
         runs are skipped and unfinished ones resume. Scoring tokens: pipeline CKD, owner
         NoHaxJustTuL.
collect: val top-1 from each ckd_* best.pt, per-config mean (min-max) over seeds next to
         the c_light_v2 baseline. Writes TSL_DATA_ROOT/sweeps/ckd/results.csv.

Validation only: no test logits and nothing in results/runs.csv. Score the chosen config
with pipelines.c_light.train --test, export_onnx, benchmark and tsl.metrics score
(fusion/README.md).
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

PIPELINE, OWNER = "CKD", "NoHaxJustTuL"
BASELINE_VAL = 81.84  # c_light_v2 val top-1, mean of seeds 0-2 (pipelines/c_light/FINDINGS.md)
TIE_PTS = 1.0         # Pipeline C's rule: within 1 point is a tie
DEFAULT = (0.7, 2.0)  # proposal 7b starting values; wins ties
NAME = re.compile(r"^ckd_a(\d+)_t([\d.]+)_s(\d+)$")


def run_name(alpha: float, temperature: float, seed: int) -> str:
    return f"ckd_a{round(alpha * 100):02d}_t{temperature:g}_s{seed}"


def parse_name(name: str) -> tuple[float, float, int] | None:
    m = NAME.match(name)
    return (int(m.group(1)) / 100, float(m.group(2)), int(m.group(3))) if m else None


def run_sets(alpha: float, temperature: float, seed: int, teacher_dir: Path) -> list[str]:
    return [
        f"run_name={run_name(alpha, temperature, seed)}",
        f"seed={seed}",
        f"pipeline={PIPELINE}",
        f"owner={OWNER}",
        f"distill.teacher={teacher_dir / f'teacher_T{temperature:g}.npy'}",
        f"distill.alpha={alpha}",
        f"distill.temperature={temperature}",
    ]


def summarize(rows: list[dict]) -> list[dict]:
    """Per (alpha, T): mean/min/max val top-1 over seeds, best mean first."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["alpha"], r["temperature"])].append(r["val_top1_pct"])
    out = [{"alpha": a, "temperature": t, "seeds": len(v), "mean": float(np.mean(v)),
            "min": float(min(v)), "max": float(max(v))} for (a, t), v in groups.items()]
    return sorted(out, key=lambda r: -r["mean"])


def choose(summary: list[dict], seeds: int = 3) -> dict | None:
    """Best mean among configs with all seeds; a tie within TIE_PTS goes to DEFAULT."""
    full = [r for r in summary if r["seeds"] >= seeds]
    if not full:
        return None
    best = full[0]
    for r in full:
        if (r["alpha"], r["temperature"]) == DEFAULT and best["mean"] - r["mean"] < TIE_PTS:
            return r
    return best


def collect(root: Path) -> list[dict]:
    import torch

    rows = []
    for best in sorted((root / "checkpoints").glob("ckd_*/best.pt")):
        parsed = parse_name(best.parent.name)
        if parsed is None:
            continue
        state = torch.load(best, map_location="cpu", weights_only=False)
        last = torch.load(best.parent / "last.pt", map_location="cpu", weights_only=False)
        if last["epoch"] + 1 < int(last["cfg"]["epochs"]):
            print(f"[ckd] {best.parent.name}: unfinished, skipped")
            continue
        a, t, s = parsed
        rows.append({"run": best.parent.name, "alpha": a, "temperature": t, "seed": s,
                     "val_top1_pct": round(100 * float(state["val_top1"]), 2),
                     "best_epoch": int(state["epoch"]) + 1})
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--alpha", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    t.add_argument("--temperature", type=float, nargs="+", default=[2.0])
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    t.add_argument("--teacher-dir", type=Path, help="default: TSL_DATA_ROOT/teachers/A_seedavg")
    sub.add_parser("collect")
    args = p.parse_args(argv)

    from tsl import config as tsl_config

    root = tsl_config.data_root()
    if args.cmd == "train":
        from pipelines.c_light.sweep import train

        teacher_dir = args.teacher_dir or root / "teachers" / "A_seedavg"
        for temp in args.temperature:
            if not (teacher_dir / f"teacher_T{temp:g}.npy").exists():
                raise SystemExit(f"no teacher for T={temp:g} in {teacher_dir}; run fusion.distill_teacher")
        runs = [(run_name(a, temp, s), run_sets(a, temp, s, teacher_dir))
                for a in args.alpha for temp in args.temperature for s in args.seeds]
        train(runs, root, root / "sweeps" / "ckd" / "logs")
        return

    rows = collect(root)
    if not rows:
        raise SystemExit("no finished ckd_* runs")
    out = root / "sweeps" / "ckd" / "results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    print("| alpha | T | Seeds | Val top-1 % mean (min-max) | vs c_light_v2 |")
    print("|---|---|---|---|---|")
    for r in summary:
        print(f"| {r['alpha']:g} | {r['temperature']:g} | {r['seeds']} | "
              f"{r['mean']:.2f} ({r['min']:.2f}-{r['max']:.2f}) | {r['mean'] - BASELINE_VAL:+.2f} |")
    print(f"| baseline c_light_v2 | - | 3 | {BASELINE_VAL:.2f} | |")
    pick = choose(summary)
    if pick:
        gain = pick["mean"] - BASELINE_VAL
        verdict = "passes" if gain >= TIE_PTS else "FAILS"
        print(f"\nchosen: alpha {pick['alpha']:g}, T {pick['temperature']:g}, val mean {pick['mean']:.2f} "
              f"({gain:+.2f} vs baseline): {verdict} the {TIE_PTS:g}-point gate")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
