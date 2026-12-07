"""Freeze the supplied labels and splits without dropping evaluation samples."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

SPLITS = ("train", "val", "test")
PROTOCOL = "tsl-scoring-v1"
DATASET_JSON = Path(__file__).resolve().parents[2] / "data" / "tsl_one_s_dataset.json"
MANIFEST_JSON = DATASET_JSON.parent / "manifests" / "evaluation-confirmed.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def fingerprint(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def string_list(values, name):
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(v, str) or not v.strip() for v in values)
    ):
        raise ValueError(f"{name} must be a nonempty JSON list of nonempty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} contains duplicate entries")
    return values


# User confirmation applies to this exact metadata content, not arbitrary inputs.
# Canonical JSON hashing ignores indentation/newlines while retaining class order.
CONFIRMED_METADATA_CONTENT_SHA256 = (
    "d5e546b1ed45b2e643fd1881adb6d0e252c7998c32dde35077a41c14e38d0922"
)
SPLIT_CONFIRMATION_SOURCE = (
    "User confirmed on 2026-12-07 that the split assignments in "
    "data/tsl_one_s_dataset.json are signer-independent."
)


def prepare_manifest(metadata_path, output_path, videos_dir=None):
    data = read_json(metadata_path)
    if not isinstance(data, list) or not data:
        raise ValueError("Metadata must be a nonempty list of gloss objects")
    classes, samples, seen = [], [], set()
    for entry in data:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("gloss"), str)
            or not entry["gloss"].strip()
        ):
            raise ValueError("Every class must have a nonempty gloss")
        label = len(classes)
        classes.append(entry["gloss"])
        instances = entry.get("instances")
        if not isinstance(instances, list) or not instances:
            raise ValueError(f"Class {entry['gloss']!r} has no instances")
        for item in instances:
            if not isinstance(item, dict):
                raise TypeError("Every instance must be an object")
            video_id, split = item.get("video_id"), item.get("split")
            if not isinstance(video_id, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]+", video_id
            ):
                raise ValueError(
                    f"Invalid video_id: {video_id!r} (use a stem, without .mp4)"
                )
            if video_id in seen:
                raise ValueError(f"Duplicate video_id in metadata: {video_id}")
            if split not in SPLITS:
                raise ValueError(f"Invalid split for {video_id}: {split!r}")
            seen.add(video_id)
            samples.append({"video_id": video_id, "split": split, "label": label})
    string_list(classes, "classes")
    samples.sort(key=lambda row: row["video_id"])
    counts = Counter(row["split"] for row in samples)
    if any(not counts[s] for s in SPLITS):
        raise ValueError("Metadata must include nonempty train, val and test splits")
    prefix_splits = defaultdict(set)
    for row in samples:
        prefix_splits[row["video_id"].split("_")[0]].add(row["split"])
    overlaps = {
        key: sorted(value)
        for key, value in sorted(prefix_splits.items())
        if len(value) > 1
    }
    metadata_content_sha256 = fingerprint(data)
    confirmed = metadata_content_sha256 == CONFIRMED_METADATA_CONTENT_SHA256
    audit = {
        "split_counts": dict(counts),
        "signer_id_source": "filename-prefix convention exposed by Clip.signer; memberships are supplied, not inferred",
        "filename_prefix_count": len(prefix_splits),
        "filename_prefix_overlap": overlaps,
        "official_split_verified": confirmed,
        "split_verification_source": SPLIT_CONFIRMATION_SOURCE if confirmed else None,
        "metadata_content_sha256": metadata_content_sha256,
        "video_inventory": None,
    }
    if videos_dir is not None:
        directory = Path(videos_dir)
        if not directory.is_dir():
            raise ValueError(f"Video directory does not exist: {directory}")
        files = [
            p
            for p in directory.rglob("*")
            if p.is_file() and p.suffix.lower() == ".mp4"
        ]
        stems = Counter(p.stem for p in files)
        audit["video_inventory"] = {
            "video_count": len(files),
            "missing_video_ids": sorted(seen - stems.keys()),
            "unlisted_video_ids": sorted(stems.keys() - seen),
            "duplicate_video_stems": sorted(
                key for key, count in stems.items() if count > 1
            ),
        }
    manifest = {
        "protocol": PROTOCOL,
        "metadata_sha256": file_sha256(metadata_path),
        "classes": classes,
        "samples": samples,
        "audit": audit,
    }
    manifest["manifest_sha256"] = fingerprint(manifest)
    if Path(output_path).exists():
        raise ValueError(
            f"Manifest already exists: {output_path}; use a new path for a revised split"
        )
    write_json(output_path, manifest)
    return manifest


def load_manifest(path):
    manifest = read_json(path)
    if not isinstance(manifest, dict) or manifest.get("protocol") != PROTOCOL:
        raise ValueError("Unsupported manifest protocol")
    payload = {
        key: value for key, value in manifest.items() if key != "manifest_sha256"
    }
    if fingerprint(payload) != manifest.get("manifest_sha256"):
        raise ValueError(
            "Manifest hash mismatch; regenerate instead of editing a manifest"
        )
    string_list(manifest["classes"], "manifest classes")
    rows = manifest.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest has no samples")
    string_list([row["video_id"] for row in rows], "manifest video_ids")
    for row in rows:
        if (
            row["split"] not in SPLITS
            or type(row["label"]) is not int
            or not 0 <= row["label"] < len(manifest["classes"])
        ):
            raise ValueError("Invalid sample split or label in manifest")
    if any(not any(row["split"] == split for row in rows) for split in SPLITS):
        raise ValueError("Manifest must include all three splits")
    return manifest


def split_samples(manifest, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    return sorted(
        (row for row in manifest["samples"] if row["split"] == split),
        key=lambda row: row["video_id"],
    )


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
    data = read_json(path)
    return tuple(
        (inst["video_id"], g["gloss"], inst["split"], int(inst["region"]))
        for g in data
        for inst in g["instances"]
    )


@cache
def classes(path: Path = DATASET_JSON) -> tuple[str, ...]:
    """Model/head labels in shared-manifest order, not sorted gloss-ID order.

    Without the runtime manifest, the versioned metadata's gloss order is the
    deterministic fallback used by prepare_manifest. Explicit custom metadata
    paths use their own gloss order.
    """
    metadata = read_json(path)
    names = string_list([entry["gloss"] for entry in metadata], "classes")
    by_id: dict[int, str] = {}
    for video_id, gloss, _, _ in _entries(path):
        gid = gloss_id(video_id)
        if by_id.setdefault(gid, gloss) != gloss:
            raise ValueError(f"gloss ID {gid} maps to multiple gloss names")
    if len(set(by_id.values())) != len(by_id):
        raise ValueError("one gloss name has several gloss IDs")
    if Path(path).resolve() == DATASET_JSON.resolve() and MANIFEST_JSON.exists():
        frozen = load_manifest(MANIFEST_JSON)["classes"]
        if set(frozen) != set(names):
            raise ValueError("Shared manifest classes do not match the source metadata")
        return tuple(frozen)
    return tuple(names)


_reported: set[tuple[str, ...]] = set()


def load_split(
    split: str, available: set[str] | None = None, path: Path = DATASET_JSON
) -> list[Clip]:
    """Return Clip metadata in shared split/class/clip order.

    Clip.signer exposes the upstream filename-prefix convention. The official
    split is disjoint per sign; it does not imply globally unseen signers.
    available retains the upstream cache-preview/training filter and reports
    missing IDs once. It never modifies the shared manifest; final scoring still
    requires every validation/test sample in that manifest.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    names = classes(path)
    entries = _entries(path)
    if Path(path).resolve() == DATASET_JSON.resolve() and MANIFEST_JSON.exists():
        manifest = load_manifest(MANIFEST_JSON)
        metadata = {vid: (gloss, region) for vid, gloss, _, region in entries}
        clips = []
        for row in split_samples(manifest, split):
            video_id, label = row["video_id"], row["label"]
            if video_id not in metadata or metadata[video_id][0] != names[label]:
                raise ValueError(f"Manifest/source metadata mismatch for {video_id}")
            clips.append(
                Clip(
                    video_id,
                    label,
                    names[label],
                    video_id.split("_", 1)[0],
                    metadata[video_id][1],
                )
            )
    else:
        indices = {name: index for index, name in enumerate(names)}
        clips = sorted(
            (
                Clip(vid, indices[gloss], gloss, vid.split("_", 1)[0], region)
                for vid, gloss, member_split, region in entries
                if member_split == split
            ),
            key=lambda clip: clip.video_id,
        )
    if available is not None:
        missing = tuple(
            clip.video_id for clip in clips if clip.video_id not in available
        )
        if missing and missing not in _reported:
            _reported.add(missing)
            print(
                f"[tsl.data] {split}: skipping {len(missing)} clips with no data: {', '.join(missing)}"
            )
        clips = [clip for clip in clips if clip.video_id in available]
    return clips
