"""Validate, align and export per-clip logits for individual-model scoring."""

import re
from pathlib import Path

import numpy as np

from .data import load_manifest, read_json, split_samples, string_list, write_json


def load_logits(logits_path, video_ids_path, classes_path, *, manifest, split):
    """Load and align a saved export; return (logits, canonical sample rows)."""
    return align_logits(
        np.load(logits_path, allow_pickle=False),
        read_json(video_ids_path),
        read_json(classes_path),
        manifest,
        split,
    )


def align_logits(logits, video_ids, classes, manifest, split):
    video_ids = string_list(list(video_ids), "video_ids")
    classes = string_list(list(classes), "classes")
    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape != (len(video_ids), len(classes)):
        raise ValueError(
            f"Expected logits shape {(len(video_ids), len(classes))}; got {logits.shape}"
        )
    if not np.issubdtype(logits.dtype, np.floating) or not np.isfinite(logits).all():
        raise ValueError(
            "Logits must be real floating-point values without NaN or infinity"
        )
    target = split_samples(manifest, split)
    expected_ids = [row["video_id"] for row in target]
    missing, extra = (
        set(expected_ids) - set(video_ids),
        set(video_ids) - set(expected_ids),
    )
    if missing or extra:
        raise ValueError(
            f"Prediction IDs do not match {split}: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    if set(classes) != set(manifest["classes"]):
        raise ValueError("Prediction classes do not match manifest glosses exactly")
    row_index = {key: i for i, key in enumerate(video_ids)}
    column_index = {key: i for i, key in enumerate(classes)}
    aligned = logits[
        np.ix_(
            [row_index[key] for key in expected_ids],
            [column_index[key] for key in manifest["classes"]],
        )
    ]
    return aligned, target


def run_prefix(pipeline, owner, seed, split):
    for name, value in (("pipeline", pipeline), ("owner", owner)):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(
                f"{name} must use only ASCII letters, digits, underscores or hyphens"
            )
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if split not in ("val", "test"):
        raise ValueError("Only val and test predictions are scored/exported")
    return f"{pipeline}_{owner}_seed{seed}_{split}"


def export_logits(
    logits,
    video_ids,
    classes,
    *,
    manifest_path,
    split,
    output_dir,
    pipeline,
    owner,
    seed,
):
    """Align rows/columns and save one model's raw logits + ID/class sidecars.

    `classes` must describe the actual model output column order, and video_ids
    the actual inference row order. Never substitute IDs from a shuffled loader.
    """
    manifest = load_manifest(manifest_path)
    aligned, rows = align_logits(logits, video_ids, classes, manifest, split)
    prefix = run_prefix(pipeline, owner, seed, split)
    output_dir = Path(output_dir)
    paths = {
        "logits": output_dir / f"{prefix}_logits.npy",
        "video_ids": output_dir / f"{prefix}_video_ids.json",
        "classes": output_dir / f"{prefix}_classes.json",
    }
    if any(path.exists() for path in paths.values()):
        raise ValueError(
            f"Prediction export already exists for {prefix}; use a new output directory"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(paths["logits"], aligned, allow_pickle=False)
    write_json(paths["video_ids"], [row["video_id"] for row in rows])
    write_json(paths["classes"], manifest["classes"])
    return paths
