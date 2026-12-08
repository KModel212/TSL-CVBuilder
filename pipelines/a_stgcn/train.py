"""Pipeline A: train one ST-GCN stream for one seed. Validation only; never touches test.

    python -m pipelines.a_stgcn.train --config configs/a_stgcn.yaml --stream joint --seed 0 [key=value ...]

Writes TSL_DATA_ROOT/checkpoints/<run_name>_<stream>_seed<seed>/:
  config.yaml   the resolved config (a resumed run must use the same one)
  last.pt       every epoch; rerunning the command resumes from it
  best.pt       best validation top-1
  log.csv       per-epoch train loss and validation top-1/top-5
  val_logits.npy, val_video_ids.json, classes.json
                best.pt's raw validation logits, for ensemble.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader

from tsl import config as tsl_config
from tsl import data as tsl_data
from tsl.metrics import metrics
from tsl.training import Checkpointer, pick_device, seed_everything, worker_init

from .dataset import STREAMS, KeypointDataset
from .model import build_model


def run_name(cfg: dict, stream: str, seed: int) -> str:
    return f"{cfg['run_name']}_{stream}_seed{seed}"


def loader(ds, cfg: dict, train: bool, generator=None) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=train,
        drop_last=train and len(ds) > cfg["batch_size"],
        num_workers=cfg.get("num_workers", 0),
        worker_init_fn=worker_init,
        generator=generator,
        persistent_workers=cfg.get("num_workers", 0) > 0,
    )


@torch.no_grad()
def predict(model, dl, device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Raw logits, labels and video IDs in the loader's (unshuffled) order."""
    model.eval()
    out, labels, ids = [], [], []
    for x, y, vid in dl:
        out.append(model(x.to(device)).float().cpu())
        labels.append(y)
        ids.extend(vid)
    return torch.cat(out).numpy().astype(np.float64), torch.cat(labels).numpy(), ids


def train_epoch(model, dl, opt, sched, cfg, device) -> float:
    model.train()
    smooth = cfg.get("label_smoothing", 0.0)
    total, n = 0.0, 0
    for x, y, _ in dl:
        x, y = x.to(device), y.to(device)
        if np.random.random() < cfg.get("mixup_prob", 0.0):
            lam = float(np.random.beta(cfg["mixup_alpha"], cfg["mixup_alpha"]))
            perm = torch.randperm(x.shape[0], device=device)
            logits = model(lam * x + (1 - lam) * x[perm])
            loss = lam * F.cross_entropy(logits, y, label_smoothing=smooth) + (
                1 - lam
            ) * F.cross_entropy(logits, y[perm], label_smoothing=smooth)
        else:
            loss = F.cross_entropy(model(x), y, label_smoothing=smooth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        total += float(loss.detach()) * x.shape[0]
        n += x.shape[0]
    return total / max(n, 1)


def train(cfg: dict, stream: str, seed: int, run_dir: Path | None = None, kp_dir=None,
          datasets: tuple | None = None) -> Path:
    if stream not in STREAMS:
        raise ValueError(f"stream must be one of {STREAMS}")
    run_dir = Path(run_dir) if run_dir else tsl_config.checkpoints_dir(run_name(cfg, stream, seed))
    run_dir.mkdir(parents=True, exist_ok=True)
    saved = run_dir / "config.yaml"
    resolved = {**cfg, "stream": stream, "seed": seed}
    if saved.exists() and yaml.safe_load(saved.read_text()) != resolved:
        raise ValueError(f"{saved} differs from this config; use a new run_name or delete the run")
    saved.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True))

    generator = seed_everything(seed)
    device = pick_device(cfg.get("device"))
    classes = tsl_data.classes()
    if datasets is None:
        if not tsl_data.MANIFEST_JSON.exists():
            raise FileNotFoundError(f"shared manifest missing: {tsl_data.MANIFEST_JSON}")
        datasets = (KeypointDataset.from_split("train", cfg, stream, True, kp_dir),
                    KeypointDataset.from_split("val", cfg, stream, False, kp_dir))
    train_dl = loader(datasets[0], cfg, True, generator)
    val_dl = loader(datasets[1], cfg, False)

    model = build_model(cfg, len(classes)).to(device)
    o = cfg["optimizer"]
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=o["lr"], total_steps=cfg["epochs"] * len(train_dl))
    ckpt = Checkpointer(run_dir)
    start, _ = ckpt.resume(model, opt, sched)
    if start:
        print(f"[A] resuming {run_dir.name} at epoch {start + 1}/{cfg['epochs']}")

    log_path = run_dir / "log.csv"
    for epoch in range(start, cfg["epochs"]):
        t0 = time.time()
        loss = train_epoch(model, train_dl, opt, sched, cfg, device)
        logits, labels, _ = predict(model, val_dl, device)
        m = metrics(logits, labels)
        improved = ckpt.save_best(model, m["top1_pct"], {"epoch": epoch, "val": m})
        ckpt.save_last(model, opt, sched, epoch)
        new = not log_path.exists()
        with log_path.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["epoch", "train_loss", "val_top1", "val_top5", "seconds"])
            w.writerow([epoch + 1, f"{loss:.4f}", f"{m['top1_pct']:.2f}",
                        f"{m['top5_pct']:.2f}", f"{time.time() - t0:.1f}"])
        print(f"[A] {run_dir.name} epoch {epoch + 1}/{cfg['epochs']} loss {loss:.4f} "
              f"val top1 {m['top1_pct']:.2f} top5 {m['top5_pct']:.2f}{' *' if improved else ''}")

    best = torch.load(ckpt.best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    logits, _, ids = predict(model, val_dl, device)
    np.save(run_dir / "val_logits.npy", logits, allow_pickle=False)
    (run_dir / "val_video_ids.json").write_text(json.dumps(ids))
    (run_dir / "classes.json").write_text(json.dumps(list(classes), ensure_ascii=False))
    print(f"[A] {run_dir.name}: best val top-1 {best['metric']:.2f} "
          f"(epoch {best['extra']['epoch'] + 1})")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/a_stgcn.yaml")
    p.add_argument("--stream", choices=STREAMS, default="joint")
    p.add_argument("--seed", type=int, default=None, help="default: first of config seeds")
    p.add_argument("--run-dir", type=Path, default=None, help="default: checkpoints/<run>/")
    p.add_argument("--kp-dir", type=Path, default=None, help="default: tsl.config.keypoints_dir()")
    p.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = p.parse_args(argv)
    cfg = tsl_config.load_config(args.config, args.overrides)
    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    train(cfg, args.stream, seed, args.run_dir, args.kp_dir)


if __name__ == "__main__":
    main()
