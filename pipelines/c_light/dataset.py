"""Pipeline C dataset: cached MediaPipe keypoints -> features, with training augmentation.

Files under TSL_DATA_ROOT/keypoints/mediapipe/:
    <video_id>.npy   float32 (T, 75, 4), every frame of the clip (format: web/keypoints.py)
    sizes.json       {video_id: [width, height]} of the source videos, needed for the aspect
                     ratio (python -m pipelines.c_light.video_sizes builds it from the MP4s)

Augmentation (training only, starting values [GUESS], proposal 4 / 6): rotation, scale, shear,
temporal crop, hand dropout. No horizontal flip: it would need a left/right hand swap.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import LEFT_HAND, RIGHT_HAND, feature_cfg, normalize, sample_indices, to_features
from .split import Clip

AUGMENT_DEFAULTS = {
    "rotate_deg": 15.0,
    "scale": [0.85, 1.15],
    "shear": 0.15,
    "temporal_crop": [0.8, 1.0],
    "hand_drop": 0.1,  # chance to drop each hand for the whole clip
}


def load_sizes(keypoint_dir: Path) -> dict[str, tuple[int, int]]:
    path = keypoint_dir / "sizes.json"
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Keypoint x / y are fractions of the frame, so the frame size is "
            "needed. Build it with: python -m pipelines.c_light.video_sizes --videos <folder of MP4s>"
        )
    with open(path, encoding="utf-8") as f:
        return {k: (int(v[0]), int(v[1])) for k, v in json.load(f).items()}


def augment(pts: np.ndarray, valid: np.ndarray, aug: dict, rng: np.random.Generator):
    """Random 2D affine (around the shoulder midpoint) + hand dropout. Returns new arrays."""
    pts, valid = pts.copy(), valid.copy()
    a = math.radians(rng.uniform(-aug["rotate_deg"], aug["rotate_deg"]))
    s = rng.uniform(*aug["scale"])
    sh = rng.uniform(-aug["shear"], aug["shear"])
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    mat = (s * rot @ np.array([[1.0, sh], [0.0, 1.0]])).astype(np.float32)
    pts[..., :2] = pts[..., :2] @ mat.T
    for hand in (LEFT_HAND, RIGHT_HAND):
        if rng.random() < aug["hand_drop"]:
            valid[:, hand] = False
    pts[~valid] = 0.0
    return pts, valid


class KeypointDataset(Dataset):
    """Returns (features (frames, F) float32, label, index[, teacher probs])."""

    def __init__(
        self,
        clips: list[Clip],
        keypoint_dir: Path,
        cfg: dict,
        train: bool,
        teacher: np.ndarray | None = None,
    ) -> None:
        if teacher is not None and len(teacher) != len(clips):
            raise ValueError(f"teacher has {len(teacher)} rows, split has {len(clips)} clips")
        self.clips = clips
        self.dir = keypoint_dir
        self.fc = feature_cfg(cfg)
        self.train = train
        self.teacher = teacher
        self.aug = {**AUGMENT_DEFAULTS, **(cfg.get("augment") or {})}
        self.sizes = load_sizes(keypoint_dir)
        self.cache: dict[int, np.ndarray] | None = {} if cfg.get("cache", True) else None
        missing = [c.video_id for c in clips if c.video_id not in self.sizes]
        if missing:
            raise SystemExit(f"sizes.json has no entry for {len(missing)} clips, e.g. {missing[:5]}")

    def __len__(self) -> int:
        return len(self.clips)

    def _load(self, i: int) -> np.ndarray:
        if self.cache is not None and i in self.cache:
            return self.cache[i]
        kp = np.load(self.dir / f"{self.clips[i].video_id}.npy").astype(np.float32)
        if self.cache is not None:
            self.cache[i] = kp
        return kp

    def __getitem__(self, i: int):
        clip = self.clips[i]
        kp = self._load(i)
        w, h = self.sizes[clip.video_id]
        # seeded from torch, so seed_everything() and DataLoader worker seeds apply
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)))) if self.train else None
        idx = sample_indices(len(kp), self.fc["frames"], rng, tuple(self.aug["temporal_crop"]))
        pts, valid = normalize(kp[idx], w / h, self.fc["conf_threshold"])
        if self.train:
            pts, valid = augment(pts, valid, self.aug, rng)
        x = torch.from_numpy(to_features(pts, valid, self.fc))
        item = (x, clip.label, i)
        if self.teacher is not None:
            item += (torch.from_numpy(self.teacher[i].astype(np.float32)),)
        return item
