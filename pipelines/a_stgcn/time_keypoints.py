"""Time MediaPipe Holistic keypoint extraction from RAW clips (for score --keypoint-ms).

    python -m pipelines.a_stgcn.time_keypoints --videos-dir TSL-ONE-S \
        --hardware "M3 Pro MacBook, CPU" --output PATH/keypoint_timing.json

Runs the training extractor (preprocess.extract_mediapipe.extract_clip, the same
model and options as the cache) on the 100 validation clips measure_latency uses,
one at a time after a short warm-up, and reports ms per clip. The time covers
decoding the MP4 and running MediaPipe on every frame; it reads no cache. Shared by
every keypoint model (A, C), so one measurement can be reused on the same hardware.
"""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np

from tsl import data as tsl_data
from tsl import mediapipe_holistic as mph


def main(argv: list[str] | None = None) -> None:
    from preprocess.extract_mediapipe import extract_clip

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--videos-dir", type=Path, required=True, help="folder of raw MP4s")
    p.add_argument("--hardware", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clips", type=int, default=100)
    p.add_argument("--warmup", type=int, default=3)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error(f"{args.output} exists")

    samples = tsl_data.split_samples(tsl_data.load_manifest(tsl_data.MANIFEST_JSON), "val")
    pick = np.linspace(0, len(samples) - 1, args.clips, dtype=int)
    ids = [samples[i]["video_id"] for i in pick]
    model = mph.model_path()
    for vid in ids[: args.warmup]:
        extract_clip(args.videos_dir / f"{vid}.mp4", model)
    per_clip, frames = [], []
    for n, vid in enumerate(ids, 1):
        start = time.perf_counter_ns()
        clip = extract_clip(args.videos_dir / f"{vid}.mp4", model)
        per_clip.append((time.perf_counter_ns() - start) / 1e6)
        frames.append(int(clip.shape[0]))
        print(f"\r[time_keypoints] {n}/{len(ids)} {np.mean(per_clip):.0f} ms/clip", end="")
    print()
    ms = np.array(per_clip)
    tsl_data.write_json(args.output, {
        "mean_ms": float(ms.mean()),
        "std_ms": float(ms.std()),
        "p50_ms": float(np.percentile(ms, 50)),
        "ms_per_frame": float(ms.sum() / sum(frames)),
        "n_clips": len(ids),
        "warmup_clips": args.warmup,
        "hardware": args.hardware,
        "platform": platform.platform(),
        "mediapipe_version": mph.MEDIAPIPE_VERSION,
        "scope": "raw MP4 decode + MediaPipe Holistic on every frame, one clip at a time",
        "video_ids": ids,
        "per_clip_ms": per_clip,
    })
    print(f"[time_keypoints] {ms.mean():.1f} ms/clip -> {args.output}")


if __name__ == "__main__":
    main()
