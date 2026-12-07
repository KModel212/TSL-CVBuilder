"""Write sizes.json ({video_id: [width, height]}) next to the keypoint .npy files.

    python -m pipelines.c_light.video_sizes --videos TSL-ONE-S [--data-root DIR]

Keypoint x / y are fractions of the frame, and TSL-ONE-S clips differ in size (all portrait),
so features.py needs each clip's aspect ratio. Reads only the video headers (OpenCV).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import data_root, keypoint_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True, help="folder with <video_id>.mp4")
    p.add_argument("--data-root", help="default: TSL_DATA_ROOT")
    p.add_argument("--out", help="default: <data root>/keypoints/mediapipe/sizes.json")
    args = p.parse_args()

    import cv2

    out = Path(args.out) if args.out else keypoint_dir(data_root(args.data_root)) / "sizes.json"
    sizes = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for path in sorted(Path(args.videos).glob("*.mp4")):
        cap = cv2.VideoCapture(str(path))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w and h:
            sizes[path.stem] = [w, h]
        else:
            print(f"could not read size: {path.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sizes, indent=0, sort_keys=True), encoding="utf-8")
    print(f"wrote {len(sizes)} sizes to {out}")


if __name__ == "__main__":
    main()
