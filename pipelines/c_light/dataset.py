"""Pipeline C dataset: prepared keypoint clips -> features, with training augmentation.

The clips come from tsl.keypoints.load_split_keypoints(split, joints): the teammate's
MediaPipe cache (TSL_DATA_ROOT/keypoints/mediapipe/, (T, 553, 4) + manifest.json with each
clip's width / height), already through tsl.keypoints.prepare(). All of them stay in memory.

Augmentation (training only, starting values [GUESS], proposal 4 / 6): temporal crop,
rotation, scale, shear, hand dropout, and an optional horizontal flip that swaps the
hands (tsl.keypoints.hflip), off by default.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import Dataset

from tsl import keypoints as tsl_kp

from .features import feature_cfg, hand_columns, temporal_crop, to_features

AUGMENT_DEFAULTS = {
    "rotate_deg": 15.0,
    "scale": [0.85, 1.15],
    "shear": 0.15,
    "temporal_crop": [0.8, 1.0],
    "hand_drop": 0.1,  # chance to drop each hand for the whole clip
    "hflip": 0.0,  # chance to mirror the clip (hands swapped)
}


def augment(clip: np.ndarray, joints: str, aug: dict, rng: np.random.Generator) -> np.ndarray:
    """Prepared (T, J, 4) -> a new augmented copy. Missing points stay exactly 0."""
    if rng.random() < aug["hflip"]:
        clip = tsl_kp.hflip(clip, joints)
    clip = clip.copy()
    a = math.radians(rng.uniform(-aug["rotate_deg"], aug["rotate_deg"]))
    s = rng.uniform(*aug["scale"])
    sh = rng.uniform(-aug["shear"], aug["shear"])
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    mat = (s * rot @ np.array([[1.0, sh], [0.0, 1.0]])).astype(np.float32)
    clip[..., :2] = clip[..., :2] @ mat.T
    for cols in hand_columns(joints):
        if rng.random() < aug["hand_drop"]:
            clip[:, cols, 3] = 0.0
    clip[clip[..., 3] <= 0] = 0.0
    return clip


class KeypointDataset(Dataset):
    """Returns (features (frames, F) float32, label, index[, teacher probs])."""

    def __init__(
        self,
        arrays: list[np.ndarray],
        labels: list[int],
        cfg: dict,
        train: bool,
        teacher: np.ndarray | None = None,
    ) -> None:
        if len(arrays) != len(labels):
            raise ValueError(f"{len(arrays)} clips but {len(labels)} labels")
        if teacher is not None and len(teacher) != len(arrays):
            raise ValueError(f"teacher has {len(teacher)} rows, split has {len(arrays)} clips")
        self.arrays = arrays
        self.labels = labels
        self.fc = feature_cfg(cfg)
        self.train = train
        self.teacher = teacher
        self.aug = {**AUGMENT_DEFAULTS, **(cfg.get("augment") or {})}

    def __len__(self) -> int:
        return len(self.arrays)

    def __getitem__(self, i: int):
        clip = self.arrays[i]
        if self.train:
            # seeded from torch, so seed_everything() and DataLoader worker seeds apply
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
            clip = temporal_crop(clip, rng, tuple(self.aug["temporal_crop"]))
        clip = tsl_kp.resample(clip, self.fc["frames"])
        if self.train:
            clip = augment(clip, self.fc["joints"], self.aug, rng)
        item = (torch.from_numpy(to_features(clip, self.fc)), self.labels[i], i)
        if self.teacher is not None:
            item += (torch.from_numpy(self.teacher[i].astype(np.float32)),)
        return item
