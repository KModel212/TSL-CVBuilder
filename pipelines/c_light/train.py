"""Pipeline C training entry point.

    python -m pipelines.c_light.train --config configs/c_light.yaml [--set key=value ...]
        [--data-root DIR] [--test [--force]] [--log --note "what changed"] [--stop-after N]

- Trains on the official train split, picks best.pt on VALIDATION top-1 only.
- Saves TSL_DATA_ROOT/checkpoints/<run_name>/last.pt every epoch and resumes from it
  automatically (Colab / Kaggle sessions die). --stop-after N ends this session after N epochs.
- At the end: val logits + top-1 / top-5, params, CPU ms/clip. --test runs the test set ONCE
  (refuses if its logits already exist, unless --force). --log adds a row to results/runs.csv.
- Distillation: set distill.teacher to a .npy of teacher probabilities (see README.md).
"""

from __future__ import annotations

import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import (
    append_result,
    benchmark_ms,
    checkpoint_dir,
    count_params,
    data_root,
    hardware,
    keypoint_dir,
    load_config,
    logits_path,
    rng_state,
    save_logits,
    seed_everything,
    set_rng_state,
    topk_accuracy,
)
from .dataset import KeypointDataset
from .features import feature_cfg, feature_dim
from .model import build_model
from .split import keep_available, load_split


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/c_light.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    p.add_argument("--data-root", help="default: TSL_DATA_ROOT")
    p.add_argument("--device", help="cpu, cuda or mps (default: cuda if available, else cpu)")
    p.add_argument("--stop-after", type=int, help="train at most N epochs in this session")
    p.add_argument("--test", action="store_true", help="evaluate the test set once (final models only)")
    p.add_argument("--force", action="store_true", help="allow --test when test logits already exist")
    p.add_argument("--log", action="store_true", help="append a row to results/runs.csv")
    p.add_argument("--note", default="", help="'what_changed' column for --log")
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


def full_split_logits(logits: np.ndarray, kept_rows: list[int], n_total: int) -> np.ndarray:
    """Logits in full JSON split order; clips with no keypoints get NaN rows."""
    full = np.full((n_total, logits.shape[1]), np.nan, np.float32)
    full[kept_rows] = logits
    return full


def load_teacher(cfg: dict, n_train_total: int, kept_rows: list[int]) -> np.ndarray | None:
    path = (cfg.get("distill") or {}).get("teacher")
    if not path:
        return None
    probs = np.load(path).astype(np.float32)
    if probs.shape[0] != n_train_total:
        raise SystemExit(f"teacher {path}: {probs.shape[0]} rows, train split has {n_train_total}")
    return probs[kept_rows]


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.set)
    seed, owner, run_name = int(cfg.get("seed", 0)), str(cfg.get("owner", "me")), cfg["run_name"]
    seed_everything(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    root = data_root(args.data_root)
    kdir = keypoint_dir(root)
    labels, splits = load_split()
    sets = {}
    for name in ("train", "val") + (("test",) if args.test else ()):
        clips = splits[name]
        kept = keep_available(clips, kdir, name)
        index = {c: i for i, c in enumerate(clips)}
        sets[name] = (kept, [index[c] for c in kept], len(clips))

    if args.test:
        test_out = logits_path(root, "test", owner, seed)
        if test_out.exists() and not args.force:
            raise SystemExit(f"{test_out} exists: the test set runs once per final model (use --force)")

    teacher = load_teacher(cfg, sets["train"][2], sets["train"][1])
    train_ds = KeypointDataset(sets["train"][0], kdir, cfg, train=True, teacher=teacher)
    val_ds = KeypointDataset(sets["val"][0], kdir, cfg, train=False)
    train_loader = make_loader(train_ds, cfg, shuffle=True)
    val_loader = make_loader(val_ds, cfg, shuffle=False)
    y_val = np.array([c.label for c in sets["val"][0]])

    in_dim = feature_dim(cfg)
    model = build_model(cfg, in_dim, len(labels)).to(device)
    o = cfg["optimizer"]
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o.get("weight_decay", 0.0))
    sched = make_scheduler(opt, cfg, len(train_loader))
    print(f"[c_light] {cfg.get('model', 'cnn1d')}: {count_params(model):,} params, input {in_dim}, "
          f"train {len(train_ds)} / val {len(val_ds)} clips, device {device}")

    ckpt_dir = checkpoint_dir(root, run_name)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta = {"cfg": cfg, "features": feature_cfg(cfg), "in_dim": in_dim, "labels": labels}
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
        val_top1 = topk_accuracy(predict(model, val_loader, device), y_val, 1)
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

    best_state = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    val_logits = predict(model, val_loader, device)
    save_logits(root, "val", full_split_logits(val_logits, sets["val"][1], sets["val"][2]), owner, seed)
    result = {
        "val_top1": topk_accuracy(val_logits, y_val, 1),
        "val_top5": topk_accuracy(val_logits, y_val, 5),
        "params": count_params(model),
    }

    cpu_model = copy.deepcopy(model).cpu().eval()
    example = val_ds[0][0][None] if len(val_ds) else torch.zeros(1, cfg.get("frames", 32), in_dim)
    with torch.no_grad():
        result["ms_per_clip"] = benchmark_ms(lambda: cpu_model(example))

    if args.test:
        kept, rows, n_total = sets["test"]
        test_ds = KeypointDataset(kept, kdir, cfg, train=False)
        test_logits = predict(model, make_loader(test_ds, cfg, shuffle=False), device)
        y_test = np.array([c.label for c in kept])
        save_logits(root, "test", full_split_logits(test_logits, rows, n_total), owner, seed)
        result["test_top1"] = topk_accuracy(test_logits, y_test, 1)
        result["test_top5"] = topk_accuracy(test_logits, y_test, 5)

    print(f"[c_light] best epoch {best_state['epoch'] + 1}: "
          + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v:,}" for k, v in result.items())
          + f"  (CPU: {hardware()})")

    if args.log:
        append_result({
            "who": owner,
            "pipeline": "C",
            "input": "kp",
            "what_changed": args.note,
            "seeds": seed,
            "val_top1": f"{result['val_top1']:.4f}",
            "test_top1": f"{result['test_top1']:.4f}" if "test_top1" in result else "",
            "test_top5": f"{result['test_top5']:.4f}" if "test_top5" in result else "",
            "ms_per_clip": f"{result['ms_per_clip']:.2f}",
            "hardware": hardware(),
            "params": result["params"],
            "notes": f"{cfg.get('model', 'cnn1d')} frames={cfg.get('frames', 32)} run={run_name}",
        })
        print("[c_light] row added to results/runs.csv")


if __name__ == "__main__":
    main()
