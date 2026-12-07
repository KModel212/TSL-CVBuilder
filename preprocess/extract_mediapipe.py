"""Run MediaPipe Holistic on every clip, save .npy with confidence (proposal 3.3).

Output, under --out (default TSL_DATA_ROOT/keypoints/mediapipe/):
- <video_id>.npy: (T, 553, 4) float32, layout in src/tsl/mediapipe_holistic.py.
- manifest.json: versions, model hash, options, per-clip T / fps / size / detection
  rates, and the clips that failed. Rebuilt from the .npy files on disk every run.

Only videos whose id is in the metadata (--metadata, default
data/tsl_one_s_dataset.json) are extracted. Videos without a metadata entry have no
label; they are listed under "excluded", and metadata entries without a video under
"no_video" (see docs/data_check.md). Neither counts as "missing".

Every frame of every labelled MP4 in --src is processed at full size: no resizing, cropping,
resampling or trimming (trim_rest.py does trimming later). Clips that already have an
.npy are skipped, so an interrupted run can be restarted.

    python -m preprocess.extract_mediapipe --src TSL-ONE-S --workers 8
"""

from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")  # quiet MediaPipe's C++ logging
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from tsl import config
from tsl.data import DATASET_JSON, read_json
from tsl import mediapipe_holistic as mph

DEFAULT_FPS = 30.0  # only if the container reports none


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        return {
            "fps": fps if fps and fps > 0 else DEFAULT_FPS,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        cap.release()


def extract_clip(path: Path, model: Path) -> np.ndarray:
    """All frames of one video -> (T, 553, 4) float32. A new landmarker per clip."""
    import mediapipe as mp

    fps = video_info(path)["fps"]
    frames = []
    cap = cv2.VideoCapture(str(path))
    try:
        with mph.make_holistic_landmarker(model) as landmarker:
            i = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break  # the decoded count is the truth, not CAP_PROP_FRAME_COUNT
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, round(i * 1000 / fps))
                frames.append(mph.result_to_array(result))
                i += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    return np.stack(frames)


def save_atomic(arr: np.ndarray, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, dest)


def _work(path: Path, out_dir: Path, model: Path) -> tuple[str, str | None]:
    try:
        save_atomic(extract_clip(path, model), out_dir / f"{path.stem}.npy")
        return path.stem, None
    except Exception:  # noqa: BLE001 - one bad clip must not stop the run
        return path.stem, traceback.format_exc(limit=3)


def clip_stats(clip: np.ndarray) -> dict:
    """T and per-part detection rate (fraction of frames) for one (T, 553, 4) clip."""
    rates = {name: round(float(d.mean()), 4) for name, d in mph.detected(clip).items()}
    return {"frames": int(clip.shape[0]), "detection_rate": rates}


def metadata_ids(path: Path) -> set[str]:
    """Every video_id in the dataset metadata (a list of {gloss, instances})."""
    return {inst["video_id"] for entry in read_json(path) for inst in entry["instances"]}


def build_manifest(src: Path, out_dir: Path, errors: dict[str, str],
                   labelled: set[str]) -> dict:
    """Scan every .npy in out_dir. failed: clips that raised this run (with the error);
    missing: labelled clips in src that have no .npy (not attempted yet, or failed);
    excluded: videos in src with no metadata entry; no_video: the reverse."""
    import mediapipe as mp

    all_videos = {p.stem: p for p in sorted(src.glob("*.mp4"))}
    videos = {k: v for k, v in all_videos.items() if k in labelled}
    clips = {}
    for npy in tqdm(sorted(out_dir.glob("*.npy")), desc="manifest", leave=False):
        entry = clip_stats(np.load(npy, mmap_mode="r"))
        if npy.stem in videos:
            entry.update(video_info(videos[npy.stem]))
        clips[npy.stem] = entry
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mediapipe_version": mp.__version__,
        "model_url": mph.MODEL_URL,
        "model_sha256": mph.MODEL_SHA256,
        "running_mode": "VIDEO",
        "delegate": "CPU",
        "options": mph.OPTIONS,
        "layout": {
            "shape": ["T", mph.N_POINTS, len(mph.CHANNELS)],
            "dtype": "float32",
            "channels": list(mph.CHANNELS),
            "parts": {k: [s.start, s.stop] for k, s in mph.PARTS.items()},
            "coords": "normalized image (0-1 per axis)",
            "conf": "pose: visibility; hands/face: 1 if detected else 0; missing part: all 0",
        },
        "n_clips": len(clips),
        "clips": clips,
        "failed": {vid: err for vid, err in errors.items() if vid not in clips},
        "missing": [vid for vid in videos if vid not in clips],
        "excluded": sorted(set(all_videos) - labelled),
        "no_video": sorted(labelled - set(all_videos)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, help="folder of MP4s (default TSL_DATA_ROOT/raw)")
    ap.add_argument("--out", type=Path, help="default TSL_DATA_ROOT/keypoints/mediapipe")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, help="only the first N clips (sorted by id)")
    ap.add_argument("--ids", nargs="+", help="only these video ids")
    ap.add_argument("--metadata", type=Path, default=DATASET_JSON,
                    help="dataset JSON; videos not listed in it are skipped")
    args = ap.parse_args(argv)

    src = args.src or config.raw_dir()
    out_dir = args.out or config.keypoints_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    model = mph.model_path()  # download + verify once, before the workers start

    labelled = metadata_ids(args.metadata)
    all_videos = sorted(src.glob("*.mp4"))
    if not all_videos:
        print(f"no .mp4 files in {src}", file=sys.stderr)
        return 1
    videos = [p for p in all_videos if p.stem in labelled]
    if len(videos) < len(all_videos):
        print(f"excluding {len(all_videos) - len(videos)} videos with no metadata entry")
    if args.ids:
        wanted = set(args.ids)
        videos = [p for p in videos if p.stem in wanted]
    if args.limit:
        videos = videos[: args.limit]
    todo = [p for p in videos if not (out_dir / f"{p.stem}.npy").exists()]
    print(f"{len(videos)} clips selected, {len(videos) - len(todo)} already done, "
          f"{len(todo)} to extract with {args.workers} workers")

    errors: dict[str, str] = {}
    if args.workers == 1:
        results = (_work(p, out_dir, model) for p in todo)
        for vid, err in tqdm(results, total=len(todo), desc="extract"):
            if err:
                errors[vid] = err
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(_work, p, out_dir, model) for p in todo]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="extract"):
                vid, err = fut.result()
                if err:
                    errors[vid] = err
    for vid, err in errors.items():
        print(f"FAILED {vid}: {err.strip().splitlines()[-1]}", file=sys.stderr)

    manifest = build_manifest(src, out_dir, errors, labelled)
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, out_dir / "manifest.json")
    print(f"manifest: {manifest['n_clips']} clips, {len(manifest['failed'])} failed, "
          f"{len(manifest['missing'])} labelled in --src without .npy, "
          f"{len(manifest['excluded'])} excluded "
          f"-> {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
