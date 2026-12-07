"""Official split from tsl_one_s_dataset.json (proposal 3.2).

Fixed orders (fusion relies on them; every pipeline's logits rows must follow them):
- Class index: classes sorted by the 4-digit gloss ID (the last field of video_id,
  e.g. 0238 in 11_07_0238), not by JSON order. 184 classes.
- Clip order: within a split, clips sorted by video_id.

video_id = <signer>_<category>_<gloss id>. Signer = the 01-29 prefix (each signer has
one region). The official split is signer-disjoint PER SIGN only: within one gloss,
the val/test signers never appear in its train set, but signers overlap across glosses.

Clip mismatches (JSON entries without a file, files without a JSON entry) are tracked
in docs/data_check.md. Pass `available` to drop clips whose data is missing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DATASET_JSON = Path(__file__).resolve().parents[2] / "tsl_one_s_dataset.json"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Clip:
    video_id: str
    label: int
    gloss: str
    signer: str
    region: int


def gloss_id(video_id: str) -> int:
    return int(video_id.rsplit("_", 1)[1])


@cache
def _entries(path: Path = DATASET_JSON) -> tuple[tuple[str, str, str, int], ...]:
    """(video_id, gloss, split, region) for every JSON instance."""
    data = json.loads(Path(path).read_text())
    return tuple(
        (inst["video_id"], g["gloss"], inst["split"], int(inst["region"]))
        for g in data
        for inst in g["instances"]
    )


@cache
def classes(path: Path = DATASET_JSON) -> tuple[str, ...]:
    """Gloss names; index = label. Sorted by gloss ID."""
    by_id: dict[int, str] = {}
    for vid, gloss, _, _ in _entries(path):
        gid = gloss_id(vid)
        if by_id.setdefault(gid, gloss) != gloss:
            raise ValueError(f"gloss ID {gid} maps to both {by_id[gid]!r} and {gloss!r}")
    if len(set(by_id.values())) != len(by_id):
        raise ValueError("one gloss name has several gloss IDs")
    return tuple(by_id[k] for k in sorted(by_id))


_reported: set[tuple[str, ...]] = set()


def load_split(
    split: str, available: set[str] | None = None, path: Path = DATASET_JSON
) -> list[Clip]:
    """Clips of one split, sorted by video_id.

    available: video IDs that have data (e.g. keypoint .npy files). Clips not in it are
    skipped, and their IDs printed once per process.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    label = {g: i for i, g in enumerate(classes(path))}
    clips = sorted(
        (
            Clip(vid, label[gloss], gloss, vid.split("_", 1)[0], region)
            for vid, gloss, s, region in _entries(path)
            if s == split
        ),
        key=lambda c: c.video_id,
    )
    if available is not None:
        missing = tuple(c.video_id for c in clips if c.video_id not in available)
        if missing and missing not in _reported:
            _reported.add(missing)
            print(f"[tsl.data] {split}: skipping {len(missing)} clips with no data: "
                  f"{', '.join(missing)}")
        clips = [c for c in clips if c.video_id in available]
    return clips
