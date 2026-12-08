"""Time MediaPipe keypoint extraction per raw clip, for `tsl.metrics score --keypoint-ms`.

    python -m preprocess.time_mediapipe --src TSL-ONE-S --hardware "MacBook Air M3, 8 GB" \
        [--out keypoint_timing.json]

docs/scoring.md: keypoint time must come from raw clips, not cache reads. This runs
preprocess.extract_mediapipe.extract_clip (decode every frame, MediaPipe Holistic, one
landmarker per clip, exactly as the cache was made) on the same 100 validation clips that
tsl.metrics.measure_latency times, one clip at a time in this process, after a warm-up clip.
Use the mean as --keypoint-ms, `n_clips` as --preprocessing-clips and the hardware as
--preprocessing-hardware. Run it on an otherwise idle machine.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from tsl import data
from tsl import mediapipe_holistic as mph

from .extract_mediapipe import extract_clip


def benchmark_ids(manifest: Path, n: int = 100) -> list[str]:
    """The validation IDs tsl.metrics.measure_latency picks (evenly spaced, manifest order)."""
    samples = data.split_samples(data.load_manifest(manifest), "val")
    return [samples[i]["video_id"] for i in np.linspace(0, len(samples) - 1, n, dtype=int)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True, help="folder of the raw TSL-ONE-S .mp4 files")
    p.add_argument("--hardware", required=True, help="describe the machine")
    p.add_argument("--manifest", type=Path, default=data.MANIFEST_JSON)
    p.add_argument("--out", type=Path, help="write the timings as JSON here")
    args = p.parse_args()

    ids = benchmark_ids(args.manifest)
    paths = [args.src / f"{vid}.mp4" for vid in ids]
    missing = [str(x) for x in paths if not x.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} raw clips not found, e.g. {missing[0]}")
    model = mph.model_path()
    extract_clip(paths[0], model)  # warm-up: model file, imports, first graph build

    ms, frames = [], []
    for i, path in enumerate(paths, 1):
        t0 = time.perf_counter_ns()
        clip = extract_clip(path, model)
        ms.append((time.perf_counter_ns() - t0) / 1e6)
        frames.append(len(clip))
        if i % 20 == 0:
            print(f"{i}/{len(paths)} clips, mean so far {np.mean(ms):.1f} ms/clip", flush=True)

    ms_arr, fr = np.array(ms), np.array(frames)
    report = {
        "what": "raw .mp4 -> (T, 553, 4) MediaPipe Holistic keypoints per clip, preprocess.extract_mediapipe.extract_clip",
        "hardware": args.hardware,
        "n_clips": len(ms),
        "video_ids": ids,
        "mean_ms": float(ms_arr.mean()),
        "median_ms": float(np.median(ms_arr)),
        "p95_ms": float(np.percentile(ms_arr, 95)),
        "mean_frames": float(fr.mean()),
        "mean_ms_per_frame": float(ms_arr.sum() / fr.sum()),
        "per_clip_ms": [round(x, 3) for x in ms],
    }
    if args.out:
        data.write_json(args.out, report)
        print(f"wrote {args.out}")
    print(f"mean {report['mean_ms']:.1f} ms/clip  median {report['median_ms']:.1f}  p95 {report['p95_ms']:.1f}  "
          f"({report['mean_frames']:.0f} frames/clip, {report['mean_ms_per_frame']:.1f} ms/frame, "
          f"{len(ms)} val clips, {args.hardware})")


if __name__ == "__main__":
    main()
