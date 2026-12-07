"""Official signer-independent split from tsl_one_s_dataset.json (proposal 3.2).

Class index = gloss order in the JSON (same as web/labels.py).
Clip order inside a split = JSON order (gloss, then instance). Logits and teacher
probabilities are saved in this order, so never shuffle it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .common import DATASET_JSON

SPLITS = ("train", "val", "test")
EXPECTED = {"train": 3327, "val": 468, "test": 357}


@dataclass(frozen=True)
class Clip:
    video_id: str
    label: int

    @property
    def signer(self) -> str:
        return self.video_id[:2]


def load_split(path: str | Path = DATASET_JSON) -> tuple[list[str], dict[str, list[Clip]]]:
    """Return (labels, {split: [Clip, ...]}) for all clips listed in the JSON."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    labels = [item["gloss"] for item in data]
    splits: dict[str, list[Clip]] = {s: [] for s in SPLITS}
    for label, item in enumerate(data):
        for inst in item["instances"]:
            splits[inst["split"]].append(Clip(inst["video_id"], label))
        _check_signers(item)
    return labels, splits


def _check_signers(item: dict) -> None:
    """Within one gloss, a signer is in one split only.

    Note: the official split is NOT signer-independent across glosses: all 29 signers appear in
    train, and val / test clips come from signers who signed other glosses in train.
    """
    seen: dict[str, str] = {}
    for inst in item["instances"]:
        signer, split = inst["video_id"][:2], inst["split"]
        if seen.setdefault(signer, split) != split:
            raise ValueError(f"gloss {item['gloss']}: signer {signer} in {seen[signer]} and {split}")


def keep_available(clips: list[Clip], keypoint_dir: Path, split: str) -> list[Clip]:
    """Drop clips with no .npy file and print their IDs once (record them in docs/data_check.md)."""
    present = [(keypoint_dir / f"{c.video_id}.npy").exists() for c in clips]
    kept = [c for c, ok in zip(clips, present) if ok]
    missing = [c.video_id for c, ok in zip(clips, present) if not ok]
    if missing:
        shown = ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else "")
        print(f"[split] {split}: {len(missing)} clips have no keypoints, skipped: {shown}")
    return kept
