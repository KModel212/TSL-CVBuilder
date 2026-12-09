"""Pipeline C training entry point.

    python -m pipelines.c_light.train --config configs/c_light.yaml [--set key=value ...]
        [--data-root DIR] [--manifest PATH] [--stop-after N] [--test]

- Data: the shared MediaPipe cache through tsl.keypoints.load_split_keypoints (split order
  and labels from tsl.data, i.e. data/manifests/evaluation-confirmed.json when present).
- Picks best.pt on VALIDATION top-1 only. Saves TSL_DATA_ROOT/checkpoints/<run_name>/last.pt
  every epoch and resumes from it automatically. --stop-after N ends this session after N epochs.
- At the end: exports the best model's val logits with tsl.logits.export_logits to
  TSL_DATA_ROOT/logits/<run_name>/ and prints the `python -m tsl.metrics score` command.
  --test also exports the test logits (once per final model: export_logits refuses to overwrite).
- Distillation: set distill.teacher to a .npy of teacher probabilities (see README.md).
"""

from __future__ import annotations

import argparse
import copy
import os
import shlex
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import (
    benchmark_ms,
    checkpoint_dir,
    count_params,
    hardware,
    load_config,
    logits_dir,
    rng_state,
    seed_everything,
    set_rng_state,
)
from .dataset import KeypointDataset
from .features import feature_cfg, feature_dim
from .model import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/c_light.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    p.add_argument("--data-root", help="default: TSL_DATA_ROOT (keypoints: TSL_KEYPOINTS_DIR if set)")
    p.add_argument("--manifest", help="shared split manifest (default: data/manifests/evaluation-confirmed.json)")
    p.add_argument("--device", help="cpu, cuda or mps (default: cuda if available, else cpu)")
    p.add_argument("--stop-after", type=int, help="train at most N epochs in this session")
    p.add_argument("--test", action="store_true", help="export test logits once (final models only)")
    return p.parse_args()


def make_loader(ds, cfg: dict, shuffle: bool) -> DataLoader:
    workers = int(cfg.get("workers", 0))
    return DataLoader(
        ds,
        batch_size=int(cfg.get("batch_size", 64)),
        shuffle=shuffle,
        num_workers=workers,
        persistent_workers=workers > 0,
        drop_last=False,
    )


def make_scheduler(opt, cfg: dict, steps_per_epoch: int):
    total = int(cfg["epochs"]) * steps_per_epoch
    lr = cfg["optimizer"]["lr"]
    name = cfg.get("schedule", "cosine")
    if name == "one_cycle":
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total)
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    raise ValueError(f"unknown schedule '{name}' (cosine, one_cycle, constant)")


def loss_fn(logits, labels, teacher, cfg: dict) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, label_smoothing=float(cfg.get("label_smoothing", 0.0)))
    if teacher is None:
        return ce
    d = cfg["distill"]
    t, alpha = float(d.get("temperature", 2.0)), float(d.get("alpha", 0.7))
    # teacher file already holds probabilities softened at temperature t
    kd = F.kl_div(F.log_softmax(logits / t, dim=1), teacher, reduction="batchmean") * t * t
    return alpha * kd + (1 - alpha) * ce


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    out = [model(batch[0].to(device)).float().cpu() for batch in loader]
    return torch.cat(out).numpy()


def top1(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(logits.argmax(1) == labels)) if len(labels) else 0.0


def load_teacher(cfg: dict, video_ids: list[str]) -> np.ndarray | None:
    """Teacher rows follow the full train split of tsl.data.load_split (video_id order)."""
    path = (cfg.get("distill") or {}).get("teacher")
    if not path:
        return None
    from tsl import data

    order = [c.video_id for c in data.load_split("train")]
    probs = np.load(path).astype(np.float32)
    if probs.shape[0] != len(order):
        raise SystemExit(f"teacher {path}: {probs.shape[0]} rows, train split has {len(order)}")
    row = {vid: i for i, vid in enumerate(order)}
    return probs[[row[v] for v in video_ids]]


def logits_file(out_dir: Path, cfg: dict, split: str) -> Path:
    from tsl.logits import run_prefix

    prefix = run_prefix(cfg["pipeline"], cfg["owner"], int(cfg["seed"]), split)
    return out_dir / f"{prefix}_logits.npy"


def export(logits, clips, classes, cfg: dict, split: str, manifest: Path, out_dir: Path) -> Path:
    from tsl.logits import export_logits

    paths = export_logits(
        logits.astype(np.float32), [c.video_id for c in clips], classes,
        manifest_path=manifest, split=split, output_dir=out_dir,
        pipeline=cfg["pipeline"], owner=cfg["owner"], seed=int(cfg["seed"]),
    )
    return paths["logits"]


def score_command(cfg: dict, split: str, manifest: Path, logits: Path, best: Path, params: int) -> str:
    from tsl.data import file_sha256

    args = [
        "python", "-m", "tsl.metrics", "score", "--manifest", str(manifest), "--logits", str(logits),
        "--split", split, "--pipeline", cfg["pipeline"], "--owner", cfg["owner"],
        "--seed", str(cfg["seed"]), "--model-name", cfg["run_name"],
        "--checkpoint-id", file_sha256(best), "--parameters", str(params), "--input-type", "keypoints",
        "--output-dir", str(logits.parent / "reports"),
    ]
    return shlex.join(args)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.set)
    cfg.setdefault("pipeline", "C")
    cfg.setdefault("owner", "Denchanon")
    cfg.setdefault("seed", 0)
    seed, run_name = int(cfg["seed"]), cfg["run_name"]
    seed_everything(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.data_root:
        os.environ["TSL_DATA_ROOT"] = args.data_root

    from tsl import config as tsl_config
    from tsl import data
    from tsl.keypoints import load_split_keypoints

    root = tsl_config.data_root()
    manifest = Path(args.manifest) if args.manifest else data.MANIFEST_JSON
    out_dir = logits_dir(root, run_name)
    if args.test:
        if not manifest.exists():
            raise SystemExit(f"--test needs the shared manifest {manifest} (ask the data lead; see docs/scoring.md)")
        if logits_file(out_dir, cfg, "test").exists():
            raise SystemExit(f"{logits_file(out_dir, cfg, 'test')} exists: the test set runs once per final model")

    fc = feature_cfg(cfg)
    classes = list(data.classes())
    sets = {name: load_split_keypoints(name, fc["joints"]) for name in ("train", "val")}
    train_clips, train_arrays = sets["train"]
    val_clips, val_arrays = sets["val"]
    teacher = load_teacher(cfg, [c.video_id for c in train_clips])
    train_ds = KeypointDataset(train_arrays, [c.label for c in train_clips], cfg, train=True, teacher=teacher)
    val_ds = KeypointDataset(val_arrays, [c.label for c in val_clips], cfg, train=False)
    train_loader = make_loader(train_ds, cfg, shuffle=True)
    val_loader = make_loader(val_ds, cfg, shuffle=False)
    y_val = np.array([c.label for c in val_clips])

    in_dim = feature_dim(cfg)
    model = build_model(cfg, in_dim, len(classes)).to(device)
    o = cfg["optimizer"]
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o.get("weight_decay", 0.0))
    sched = make_scheduler(opt, cfg, len(train_loader))
    print(f"[c_light] {cfg.get('model', 'cnn1d')}: {count_params(model):,} params, "
          f"joints {fc['joints']}, input {in_dim}, train {len(train_ds)} / val {len(val_ds)} clips, device {device}")

    ckpt_dir = checkpoint_dir(root, run_name)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta = {"cfg": cfg, "features": fc, "in_dim": in_dim, "labels": classes}
    start, best = 0, -1.0
    last_path = ckpt_dir / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state["cfg"] != cfg:
            raise SystemExit(f"{last_path} was trained with a different config: use another run_name")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        set_rng_state(state["rng"])
        start, best = state["epoch"] + 1, state["best_val_top1"]
        print(f"[c_light] resumed from {last_path} at epoch {start + 1}")

    end = int(cfg["epochs"])
    if args.stop_after is not None:
        end = min(end, start + args.stop_after)
    for epoch in range(start, end):
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            x, y = batch[0].to(device), batch[1].to(device)
            t = batch[3].to(device) if teacher is not None else None
            loss = loss_fn(model(x), y, t, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(x)
            n += len(x)
        val_top1 = top1(predict(model, val_loader, device), y_val)
        improved = val_top1 > best
        if improved:
            best = val_top1
            torch.save({**meta, "model": model.state_dict(), "epoch": epoch, "val_top1": val_top1},
                       ckpt_dir / "best.pt")
        torch.save({**meta, "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "rng": rng_state(), "epoch": epoch,
                    "best_val_top1": best}, last_path)
        print(f"epoch {epoch + 1}/{cfg['epochs']}  loss {total / max(n, 1):.4f}  "
              f"val top-1 {val_top1:.4f}{'  *best' if improved else ''}")

    if end < int(cfg["epochs"]):
        print(f"[c_light] stopped after epoch {end}; run the same command again to resume")
        return

    from tsl.metrics import metrics

    best_path = ckpt_dir / "best.pt"
    best_state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    params = count_params(model)
    val_logits = predict(model, val_loader, device)
    m = metrics(val_logits, y_val)
    cpu_model = copy.deepcopy(model).cpu().eval()
    example = val_ds[0][0][None]
    with torch.no_grad():
        ms = benchmark_ms(lambda: cpu_model(example))
    print(f"[c_light] best epoch {best_state['epoch'] + 1}: val top-1 {m['top1_pct']:.2f}%  "
          f"top-5 {m['top5_pct']:.2f}%  params {params:,}  ~{ms:.2f} ms/clip (quick CPU check, {hardware()})")

    if not manifest.exists():
        print(f"[c_light] no shared manifest at {manifest}: logits not exported. "
              "Get data/manifests/evaluation-confirmed.json from the data lead (docs/scoring.md).")
        return

    to_score = []
    val_file = logits_file(out_dir, cfg, "val")
    if val_file.exists():
        print(f"[c_light] val logits already exported: {val_file}")
    else:
        val_file = export(val_logits, val_clips, classes, cfg, "val", manifest, out_dir)
        print(f"[c_light] val logits: {val_file}")
    to_score.append(("val", val_file))

    if args.test:
        test_clips, test_arrays = load_split_keypoints("test", fc["joints"])
        test_ds = KeypointDataset(test_arrays, [c.label for c in test_clips], cfg, train=False)
        test_logits = predict(model, make_loader(test_ds, cfg, shuffle=False), device)
        test_file = export(test_logits, test_clips, classes, cfg, "test", manifest, out_dir)
        print(f"[c_light] test logits: {test_file}")
        to_score.append(("test", test_file))

    print("[c_light] score and log to results/runs.csv with (see docs/scoring.md; final reports also "
          "need --benchmark from pipelines.c_light.benchmark):")
    for split, path in to_score:
        print("  " + score_command(cfg, split, manifest, path, best_path, params))


if __name__ == "__main__":
    main()
