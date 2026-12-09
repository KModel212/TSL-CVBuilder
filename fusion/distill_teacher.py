"""Teacher probabilities for distilling Pipeline A into Pipeline C (proposal 7b).

    python -m fusion.distill_teacher [--seeds 0 1 2] [--temperatures 1 2 4] [--out DIR]

Runs the frozen Pipeline A ensemble of each seed (4 stream best.pt + val-chosen
weights.json, the same model pipelines.a_stgcn.evaluate scores) on every TRAIN clip,
averages the seeds' probabilities, and writes one softened copy per temperature:

    <out>/teacher_T{T}.npy   (3327, 184) float32, rows in tsl.data.load_split("train") order
    <out>/video_ids.json     that row order
    <out>/meta.json          checkpoint ids, temperatures and overconfidence diagnostics

Default out: TSL_DATA_ROOT/teachers/A_seedavg. Pass a file to Pipeline C with
`distill.teacher=<out>/teacher_T2.npy distill.temperature=2`.

The teacher is in-sample: A was trained on these clips, so its train predictions are
more confident than on unseen clips. The diagnostics (train top-1, mean max probability)
say how much. Train split only; this script never reads test clips.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tsl.data import write_json

# ---------------------------------------------------------------- pure helpers (tested)


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def average_probs(log_probs: list[np.ndarray]) -> np.ndarray:
    """Seed ensemble: mean of softmax over seeds. Inputs are (N, C) logits or log-probs."""
    if not log_probs:
        raise ValueError("no seeds given")
    shapes = {z.shape for z in log_probs}
    if len(shapes) != 1:
        raise ValueError(f"seeds disagree on shape: {sorted(shapes)}")
    return np.mean([softmax(z) for z in log_probs], axis=0)


def soften(probs: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(log p / T): the teacher target Pipeline C's KD loss expects at temperature T."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return softmax(np.log(np.clip(probs, 1e-12, None)) / temperature)


def check_order(ids: list[str], expected: list[str]) -> None:
    if list(ids) != list(expected):
        raise ValueError("teacher rows are not in tsl.data.load_split('train') order")


def fill_rows(ids: list[str], values: np.ndarray, expected: list[str]) -> tuple[np.ndarray, list[str]]:
    """Place per-clip rows in expected order; clips without keypoints get a uniform row.

    Pipeline C skips those clips too (tsl.keypoints.load_split_keypoints), so the
    placeholder rows are never used. Returns (rows, missing ids).
    """
    pos = {v: i for i, v in enumerate(expected)}
    unknown = [v for v in ids if v not in pos]
    if unknown:
        raise ValueError(f"{len(unknown)} ids are not in the expected split, e.g. {unknown[0]}")
    out = np.full((len(expected), values.shape[1]), 1.0 / values.shape[1])
    out[[pos[v] for v in ids]] = values
    have = set(ids)
    return out, [v for v in expected if v not in have]


def diagnostics(probs: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "top1_pct": round(100 * float(np.mean(probs.argmax(1) == labels)), 3),
        "mean_max_prob": round(float(probs.max(1).mean()), 4),
        "mean_true_prob": round(float(probs[np.arange(len(labels)), labels].mean()), 4),
    }


# ---------------------------------------------------------------- A inference


def infer_available(model, split: str, kp_dir: Path, batch: int = 64):
    """Like pipelines.a_stgcn.evaluate.infer, but skips clips with no keypoints."""
    import torch

    from tsl import keypoints as kp

    clips, arrays = kp.load_split_keypoints(split, model.cfg["joints"], kp_dir=kp_dir)
    out = []
    with torch.no_grad():
        for i in range(0, len(arrays), batch):
            per_stream = [torch.cat(t) for t in zip(*(model.inputs(a) for a in arrays[i:i + batch]))]
            out.append(model(per_stream).cpu())
    return torch.cat(out).numpy().astype(np.float64), [c.video_id for c in clips]


def seed_val_probs(logits_dir: Path, seeds: list[int]) -> np.ndarray:
    """Seed-averaged probabilities of A's already exported val logits (no new inference)."""
    from tsl import data as tsl_data
    from tsl.logits import run_prefix

    expected = [c.video_id for c in tsl_data.load_split("val")]
    out = []
    for s in seeds:
        prefix = run_prefix("A", "NoHaxJustTuL", s, "val")
        ids = json.loads((logits_dir / f"{prefix}_video_ids.json").read_text())
        check_order(ids, expected)
        out.append(np.load(logits_dir / f"{prefix}_logits.npy"))
    return average_probs(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/a_stgcn.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--temperatures", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    p.add_argument("--device", default=None, help="default: cuda > mps > cpu")
    p.add_argument("--out", type=Path, help="default: TSL_DATA_ROOT/teachers/A_seedavg")
    args = p.parse_args(argv)

    from pipelines.a_stgcn.evaluate import Ensemble
    from tsl import config as tsl_config
    from tsl import data as tsl_data
    from tsl.training import pick_device

    cfg = tsl_config.load_config(args.config)
    root = tsl_config.data_root()
    out = args.out or root / "teachers" / "A_seedavg"
    if any((out / f"teacher_T{t:g}.npy").exists() for t in args.temperatures):
        raise SystemExit(f"{out} already has teacher files; pass another --out")
    device = pick_device(args.device or cfg.get("device"))
    train_clips = tsl_data.load_split("train")
    expected = [c.video_id for c in train_clips]
    labels = np.array([c.label for c in train_clips])

    per_seed, checkpoints, seed_diag, kept, missing = [], {}, {}, None, []
    for s in args.seeds:
        model = Ensemble(cfg, s, root / "checkpoints", device)
        print(f"[teacher] A seed {s}: {model.name}, checkpoint {model.checkpoint_id[:12]}, train on {device}",
              flush=True)
        log_p, ids = infer_available(model, "train", tsl_config.keypoints_dir())
        if kept is None:
            kept = ids
        elif ids != kept:
            raise ValueError("seeds saw different train clips")
        per_seed.append(log_p)
        checkpoints[str(s)] = model.checkpoint_id
        seed_diag[str(s)] = diagnostics(softmax(log_p), labels[[expected.index(v) for v in ids]])
        print(f"[teacher]   train {seed_diag[str(s)]}", flush=True)

    kept_probs = average_probs(per_seed)
    kept_labels = labels[[expected.index(v) for v in kept]]
    probs, missing = fill_rows(kept, kept_probs, expected)
    if missing:
        print(f"[teacher] {len(missing)} train clips have no keypoints, uniform placeholder rows: {missing}")
    val_clips = tsl_data.load_split("val")
    val_probs = seed_val_probs(tsl_config.logits_dir(), args.seeds)
    meta = {
        "teacher": "Pipeline A, seed-averaged 4-stream ST-GCN ensembles (in-sample on train)",
        "seeds": args.seeds,
        "checkpoint_ids": checkpoints,
        "temperatures": args.temperatures,
        "rows": len(expected),
        "missing_keypoints_uniform_rows": missing,
        "classes": len(tsl_data.classes()),
        "train_per_seed": seed_diag,
        "train_seedavg": diagnostics(kept_probs, kept_labels),
        "train_seedavg_T2": diagnostics(soften(kept_probs, 2.0), kept_labels),
        "val_seedavg": diagnostics(val_probs, np.array([c.label for c in val_clips])),
    }
    out.mkdir(parents=True, exist_ok=True)
    for t in args.temperatures:
        path = out / f"teacher_T{t:g}.npy"
        np.save(path, soften(probs, t).astype(np.float32))
        print(f"[teacher] {path}")
    write_json(out / "video_ids.json", expected)
    write_json(out / "meta.json", meta)
    print(f"[teacher] train seed-avg {meta['train_seedavg']}  T=2 {meta['train_seedavg_T2']}")
    print(f"[teacher] val seed-avg {meta['val_seedavg']}  -> {out / 'meta.json'}")


if __name__ == "__main__":
    main()
