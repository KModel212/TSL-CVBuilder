"""Batch-1 CPU latency of a Pipeline C model for the shared scorer (docs/scoring.md).

    python -m pipelines.c_light.benchmark --checkpoint <root>/checkpoints/<run>/best.pt
        [--onnx best.onnx] [--manifest PATH] [--hardware "MacBook Air M2, 8 GB"] [--out benchmark.json]

Runs tsl.metrics.measure_latency over 100 validation clips. Loading the cached keypoints,
tsl.keypoints.prepare() and the feature step happen in prepare(), outside the timer, so the
number is the model alone (MediaPipe is measured separately). With --onnx (default: best.onnx
next to the checkpoint, if it exists) the model runs in ONNX Runtime, otherwise in PyTorch.
checkpoint_id is the SHA-256 of the .pt file the logits came from, so pass the output to
`python -m tsl.metrics score --benchmark ...` together with that checkpoint's logits.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .common import count_params, hardware
from .export_onnx import load_checkpoint
from .features import clip_features


class Runner:
    batch_size = 1
    input_type = "keypoints"
    views = 1
    device = "cpu"
    precision = "fp32"

    def __init__(self, checkpoint: Path, onnx_path: Path | None, kp_dir: Path) -> None:
        from tsl.data import file_sha256
        from tsl.keypoints import load_manifest

        model, state = load_checkpoint(checkpoint)
        self.features = state["features"]
        self.parameters = count_params(model)
        self.checkpoint_id = file_sha256(checkpoint)
        self.kp_dir = kp_dir
        self.sizes = load_manifest(kp_dir)["clips"]
        if onnx_path is not None:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self._run = lambda x: sess.run(None, {"x": x})[0]
            self.details = {"runtime": f"onnxruntime {ort.__version__}", "onnx": str(onnx_path)}
        else:
            def run(x: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    return model(torch.from_numpy(x)).numpy()

            self._run = run
            self.details = {"runtime": f"torch {torch.__version__}", "threads": torch.get_num_threads()}

    def prepare(self, video_id: str) -> np.ndarray:
        from tsl.keypoints import prepare, select

        joints = self.features["joints"]
        raw = select(np.load(self.kp_dir / f"{video_id}.npy", mmap_mode="r"), joints)
        meta = self.sizes[video_id]
        clip = prepare(raw, meta["width"], meta["height"], joints)
        return clip_features(clip, self.features)[None]

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return self._run(inputs)

    def synchronize(self) -> None:
        pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="best.pt (its SHA-256 is the checkpoint_id)")
    p.add_argument("--onnx", help="ONNX export of the same checkpoint (default: <checkpoint>.onnx if present)")
    p.add_argument("--torch", action="store_true", help="time PyTorch even if an .onnx exists")
    p.add_argument("--manifest", help="shared split manifest (default: data/manifests/evaluation-confirmed.json)")
    p.add_argument("--data-root", help="default: TSL_DATA_ROOT (keypoints: TSL_KEYPOINTS_DIR if set)")
    p.add_argument("--hardware", default=hardware(), help="describe the demo machine")
    p.add_argument("--out", help="default: benchmark.json next to the checkpoint")
    args = p.parse_args()
    if args.data_root:
        os.environ["TSL_DATA_ROOT"] = args.data_root

    from tsl import config, data
    from tsl.metrics import measure_latency

    checkpoint = Path(args.checkpoint)
    onnx_path = None if args.torch else Path(args.onnx) if args.onnx else checkpoint.with_suffix(".onnx")
    if onnx_path is not None and not onnx_path.exists():
        if args.onnx:
            raise SystemExit(f"{onnx_path} not found")
        onnx_path = None
    manifest = Path(args.manifest) if args.manifest else data.MANIFEST_JSON
    if not manifest.exists():
        raise SystemExit(f"needs the shared manifest {manifest} (ask the data lead; see docs/scoring.md)")

    runner = Runner(checkpoint, onnx_path, config.keypoints_dir())
    report = measure_latency(runner, manifest, hardware=args.hardware)
    out = Path(args.out) if args.out else checkpoint.with_name("benchmark.json")
    data.write_json(out, report)
    t = report["timing"]
    print(f"wrote {out}")
    print(f"{runner.details['runtime']}: mean {t['mean_ms']:.3f} ms/clip  p50 {t['p50_ms']:.3f}  "
          f"p95 {t['p95_ms']:.3f}  (batch 1, {t['n_clips']} val clips, {args.hardware})")


if __name__ == "__main__":
    main()
