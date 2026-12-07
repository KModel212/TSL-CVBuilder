"""Fake keypoints for testing Pipeline C before the real MediaPipe files exist.

    python -m pipelines.c_light.make_fake_keypoints --out /some/scratch/dir [--drop 4]

Writes <out>/keypoints/mediapipe/<video_id>.npy for every clip in tsl_one_s_dataset.json, in the
real format (T, 75, 4), plus sizes.json. Each class gets its own hand path, so a working model
should score well above chance (1/184) on val. Numbers from fake data mean nothing else.
Never point this at the real data root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .features import LEFT_HAND, NUM_POINTS, RIGHT_HAND
from .split import load_split

L_SH, R_SH, L_WRIST, R_WRIST = 11, 12, 15, 16


def fake_clip(label: int, rng: np.random.Generator, aspect: float) -> np.ndarray:
    cls = np.random.default_rng(1000 + label)  # class-specific motion
    start = cls.uniform(-0.6, 0.6, 2)
    freq = cls.uniform(0.5, 2.0)
    radius = cls.uniform(0.2, 0.8, 2)
    phase = cls.uniform(0, 2 * np.pi)
    uses_left = cls.random() < 0.4
    shape = cls.normal(0, 0.08, (21, 2))  # hand shape offsets, in shoulder widths

    t_len = int(rng.integers(36, 75))  # TSL-ONE-S clips are about 1.2 to 2.5 s at 30 fps
    t = np.linspace(0, 1, t_len)
    width = rng.uniform(0.35, 0.5)  # shoulder width, fraction of frame width
    center = np.array([0.5 + rng.normal(0, 0.03), 0.35 + rng.normal(0, 0.03)])

    def to_image(p: np.ndarray) -> np.ndarray:  # shoulder units -> image fractions
        x = center[0] + p[..., 0] * width
        y = center[1] + p[..., 1] * width * aspect  # same length in pixels
        return np.stack([x, y], -1)

    kp = np.zeros((t_len, NUM_POINTS, 4), np.float32)
    pose = rng.normal(0, 0.02, (t_len, 33, 2))
    pose[:, L_SH] += [0.5, 0]  # signer's left shoulder is on the image right
    pose[:, R_SH] += [-0.5, 0]
    pose[:, :11] += [0, -0.9]  # face
    pose[:, 23] += [0.35, 1.6]
    pose[:, 24] += [-0.35, 1.6]
    angle = 2 * np.pi * freq * t + phase
    wrist = start + radius * np.stack([np.cos(angle), np.sin(angle)], -1) * t[:, None]
    wrist += rng.normal(0, 0.03, wrist.shape)
    pose[:, R_WRIST] = wrist
    pose[:, L_WRIST] = [0.4, 1.4] if not uses_left else wrist * [-1, 1]
    kp[:, :33, :2] = to_image(pose)
    kp[:, :25, 3] = rng.uniform(0.7, 1.0, (t_len, 25))
    kp[:, 25:33, 3] = rng.uniform(0.0, 0.3, (t_len, 8))  # legs out of frame

    for hand, w_idx, active in ((RIGHT_HAND, R_WRIST, True), (LEFT_HAND, L_WRIST, uses_left)):
        if not active:
            continue
        pts = pose[:, w_idx][:, None, :] + shape[None] + rng.normal(0, 0.01, (t_len, 21, 2))
        seen = rng.random(t_len) > 0.1  # MediaPipe misses the hand in some frames
        kp[:, hand, :2] = to_image(pts)
        kp[:, hand, 3] = 1.0
        kp[np.ix_(~seen, hand)] = 0.0  # missing hand: all zeros, like web/keypoints.py
    kp[..., 2] = np.where(kp[..., 3] > 0, rng.normal(0, 0.05, kp.shape[:2]), 0.0)
    return kp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="fake data root (NOT the real one)")
    p.add_argument("--drop", type=int, default=4, help="leave out this many clips, like the real data")
    p.add_argument("--fraction", type=float, default=1.0,
                   help="write only this share of the clips (the full set is about 270 MB)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out) / "keypoints" / "mediapipe"
    out.mkdir(parents=True, exist_ok=True)
    _, splits = load_split()
    clips = [c for s in splits.values() for c in s]
    dropped = {clips[i].video_id for i in rng.choice(len(clips), args.drop, replace=False)}
    sizes = {}
    for c in clips:
        if c.video_id in dropped or rng.random() >= args.fraction:
            continue
        w, h = int(rng.integers(300, 500)), int(rng.integers(500, 680))
        sizes[c.video_id] = [w, h]
        np.save(out / f"{c.video_id}.npy", fake_clip(c.label, rng, w / h))
    (out / "sizes.json").write_text(json.dumps(sizes), encoding="utf-8")
    print(f"wrote {len(sizes)} fake clips to {out} (left out: {sorted(dropped)})")


if __name__ == "__main__":
    main()
