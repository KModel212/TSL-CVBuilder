"""Pipeline A: keypoint dataset, augmentation and the four ST-GCN input streams.

Clips come from tsl.keypoints.load_split_keypoints() (prepared with the shared
prepare(), in shared-manifest order), so training sees exactly what the web demo sees.

Per item: [train only] augment() -> resample to `frames` -> features(stream).
Streams (all 4 channels: 3 values + the joint's confidence):
- joint:        x, y, z
- bone:         joint minus its graph parent (graph.parents)
- joint_motion: frame differences of joints (tsl.keypoints.motion)
- bone_motion:  frame differences of bones
A value involving a missing point (conf == 0) is 0.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from tsl import keypoints as kp
from tsl import mediapipe_holistic as mph

from .graph import build

STREAMS = ("joint", "bone", "joint_motion", "bone_motion")
IN_CHANNELS = 4

AUG_DEFAULTS = {
    "temporal_crop": [0.8, 1.0],
    "rotate_deg": 15.0,
    "scale": [0.85, 1.15],
    "shear": 0.15,
    "hand_dropout": 0.1,
    "hflip_prob": 0.0,
}


def _hand_cols(joints: str) -> list[np.ndarray]:
    idx = kp.JOINT_SETS[joints]
    return [np.flatnonzero((idx >= h.start) & (idx < h.stop))
            for h in (mph.LEFT_HAND, mph.RIGHT_HAND)]


def augment(clip: np.ndarray, joints: str, aug: dict, rng: np.random.Generator) -> np.ndarray:
    """Random temporal crop, rotation/scale/shear in x-y, hand dropout and optional
    mirror (which swaps hands, see tsl.keypoints.hflip). Missing points stay 0."""
    aug = {**AUG_DEFAULTS, **(aug or {})}
    t = clip.shape[0]
    lo, hi = aug["temporal_crop"]
    length = max(1, min(t, round(t * rng.uniform(lo, hi))))
    start = int(rng.integers(0, t - length + 1))
    x = clip[start : start + length].copy()

    present = x[..., 3] > 0
    theta = np.deg2rad(rng.uniform(-aug["rotate_deg"], aug["rotate_deg"]))
    c, s = np.cos(theta), np.sin(theta)
    sh = rng.uniform(-aug["shear"], aug["shear"], 2)
    m = np.array([[c, -s], [s, c]]) @ np.array([[1.0, sh[0]], [sh[1], 1.0]])
    m *= rng.uniform(*aug["scale"])
    x[..., :2] = x[..., :2] @ m.T.astype(np.float32)
    x[..., 2] *= np.float32(np.sqrt(abs(np.linalg.det(m))))
    if rng.random() < aug["hand_dropout"]:
        cols = _hand_cols(joints)[int(rng.integers(0, 2))]
        present[:, cols] = False
    x[~present] = 0

    if rng.random() < aug["hflip_prob"]:
        x = kp.hflip(x, joints)
    return x


def _bones(clip: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """(T, J, 4) -> (T, J, 4): xyz minus parent's xyz, conf kept; 0 if either is missing."""
    out = clip.copy()
    both = (clip[..., 3] > 0) & (clip[:, parents, 3] > 0)
    out[..., :3] = np.where(both[..., None], clip[..., :3] - clip[:, parents, :3], 0)
    return out


def features(clip: np.ndarray, joints: str, stream: str) -> np.ndarray:
    """Prepared, resampled (T, J, 4) clip -> (4, T, J) float32 input for one stream."""
    if stream not in STREAMS:
        raise ValueError(f"stream must be one of {STREAMS}, got {stream!r}")
    clip = np.asarray(clip, np.float32)
    if stream.startswith("bone"):
        clip = _bones(clip, build(joints).parents)
    if stream.endswith("motion"):
        clip = np.concatenate([kp.motion(clip), clip[..., 3:]], axis=-1)
    clip = np.where((clip[..., 3:] > 0), clip, 0)  # missing points are exactly 0
    return np.ascontiguousarray(clip.transpose(2, 0, 1), dtype=np.float32)


def model_input(clip: np.ndarray, cfg: dict, stream: str) -> np.ndarray:
    """Eval-time input: prepared (T, J, 4) clip -> resample -> features. Used by
    evaluation, latency timing and the web demo."""
    return features(kp.resample(np.asarray(clip, np.float32), cfg["frames"]),
                    cfg["joints"], stream)


class KeypointDataset(Dataset):
    """Items: (x (4, frames, J) float tensor, label, video_id)."""

    def __init__(self, clips, arrays, cfg: dict, stream: str, train: bool) -> None:
        if len(clips) != len(arrays):
            raise ValueError("clips and arrays must have the same length")
        self.clips, self.arrays = clips, arrays
        self.cfg, self.stream, self.train = cfg, stream, train
        self.aug = cfg.get("augment", {})

    @classmethod
    def from_split(cls, split: str, cfg: dict, stream: str, train: bool, kp_dir=None):
        clips, arrays = kp.load_split_keypoints(split, cfg["joints"], kp_dir=kp_dir)
        return cls(clips, arrays, cfg, stream, train)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int):
        clip = self.arrays[i]
        if self.train:
            # np.random is seeded per worker by tsl.training.worker_init
            rng = np.random.default_rng(np.random.randint(0, 2**31))
            clip = augment(clip, self.cfg["joints"], self.aug, rng)
        x = model_input(clip, self.cfg, self.stream)
        c = self.clips[i]
        return torch.from_numpy(x), c.label, c.video_id
