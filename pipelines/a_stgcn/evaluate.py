"""Pipeline A: score a FROZEN model (the weighted stream ensemble of one seed).

Validation first (complete final report: logits, benchmark, keypoint time):

    python -m pipelines.a_stgcn.evaluate --split val --seed 0 \
        --hardware "MacBook ... (MPS)" --keypoint-timing PATH/keypoint_timing.json

Then test, ONCE per final model per seed (docs/scoring.md, proposal 3.4):

    python -m pipelines.a_stgcn.evaluate --split test --seed 0 --confirm-test \
        --hardware "..." --keypoint-timing PATH/keypoint_timing.json

Uses each stream's best.pt (chosen on val) and ensemble weights.json (chosen on val).
Exports logits with tsl.logits.export_logits (refuses to overwrite), times the model
with tsl.metrics.measure_latency, then tsl.metrics.score + tsl.results.save_result,
which updates results/runs.csv. Test needs the saved validation report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from tsl import config as tsl_config
from tsl import data as tsl_data
from tsl import keypoints as kp
from tsl.data import file_sha256, fingerprint, write_json
from tsl.logits import export_logits, run_prefix
from tsl.metrics import count_parameters, measure_latency, score
from tsl.results import save_result
from tsl.training import pick_device, synchronize

from .dataset import model_input
from .model import build_model
from .train import run_name

PIPELINE = "A"
OWNER = "NoHaxJustTuL"


class Ensemble:
    """The frozen pipeline-A model: one ST-GCN per stream, softmax-weighted."""

    def __init__(self, cfg: dict, seed: int, runs_root: Path, device: torch.device) -> None:
        ens = json.loads((runs_root / f"{cfg['run_name']}_ensemble_seed{seed}"
                          / "weights.json").read_text())
        self.streams, self.weights = ens["streams"], ens["weights"]
        self.classes = list(tsl_data.classes())
        self.device = device
        self.models, hashes, self.cfg = [], {}, None
        for s in self.streams:
            run_dir = runs_root / run_name(cfg, s, seed)
            run_cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
            if json.loads((run_dir / "classes.json").read_text()) != self.classes:
                raise ValueError(f"{run_dir.name}: classes differ from tsl.data.classes()")
            if self.cfg is None:
                self.cfg = run_cfg
            elif (run_cfg["joints"], run_cfg["frames"]) != (self.cfg["joints"], self.cfg["frames"]):
                raise ValueError("streams use different joints/frames")
            model = build_model(run_cfg, len(self.classes))
            best = run_dir / "best.pt"
            model.load_state_dict(torch.load(best, map_location="cpu", weights_only=False)["model"])
            self.models.append(model.to(device).eval())
            hashes[s] = file_sha256(best)
        self.checkpoint_id = fingerprint({"best_pt_sha256": hashes, "weights": self.weights})
        self.parameters = sum(count_parameters(m) for m in self.models)
        self.name = f"A_stgcn_{self.cfg['joints']}_{'+'.join(self.streams)}"

    def inputs(self, clip: np.ndarray) -> list[torch.Tensor]:
        """Prepared (T, J, 4) clip -> one (1, 4, frames, J) tensor per stream, on device."""
        return [torch.from_numpy(model_input(clip, self.cfg, s))[None].to(self.device)
                for s in self.streams]

    @torch.no_grad()
    def __call__(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        """Batched per-stream inputs -> (N, C) ensemble logits log(sum w softmax)."""
        p = sum(w * torch.softmax(m(x).float(), dim=1)
                for m, x, w in zip(self.models, inputs, self.weights))
        return torch.log(p.clamp_min(1e-12))


class Runner:
    """tsl.metrics.measure_latency runner: batch 1, all streams, inputs on device."""

    batch_size = 1
    input_type = "keypoints"
    views = 1
    precision = "fp32"

    def __init__(self, model: Ensemble, kp_dir: Path) -> None:
        self.model, self.kp_dir = model, kp_dir
        self.meta = kp.load_manifest(kp_dir)["clips"]
        self.parameters = model.parameters
        self.checkpoint_id = model.checkpoint_id
        self.device = str(model.device)
        self.details = {"streams": model.streams, "weights": model.weights,
                        "joints": model.cfg["joints"], "frames": model.cfg["frames"]}

    def prepare(self, video_id: str):
        m = self.meta[video_id]
        raw = np.load(self.kp_dir / f"{video_id}.npy")
        return self.model.inputs(kp.prepare(raw, m["width"], m["height"], self.model.cfg["joints"]))

    def predict(self, inputs):
        return self.model(inputs)

    def synchronize(self) -> None:
        synchronize(self.model.device)


@torch.no_grad()
def infer(model: Ensemble, split: str, kp_dir: Path, batch: int = 64):
    clips, arrays = kp.load_split_keypoints(split, model.cfg["joints"], kp_dir=kp_dir)
    expected = [r["video_id"] for r in tsl_data.split_samples(
        tsl_data.load_manifest(tsl_data.MANIFEST_JSON), split)]
    if [c.video_id for c in clips] != expected:
        raise ValueError(f"keypoints missing for some {split} clips; scoring needs all of them")
    out = []
    for i in range(0, len(arrays), batch):
        per_stream = [torch.cat(t) for t in zip(*(model.inputs(a) for a in arrays[i:i + batch]))]
        out.append(model(per_stream).cpu())
    return torch.cat(out).numpy().astype(np.float64), [c.video_id for c in clips]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/a_stgcn.yaml")
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--hardware", required=True, help="model hardware, e.g. 'M3 Pro MacBook, MPS'")
    p.add_argument("--device", default=None, help="default: config device, else cuda > mps > cpu")
    p.add_argument("--confirm-test", action="store_true",
                   help="required for --split test: run test inference once per final model")
    p.add_argument("--test-run-count", type=int, default=1)
    p.add_argument("--test-run-note", default="")
    t = p.add_argument_group("keypoint extraction time (from raw clips)")
    t.add_argument("--keypoint-timing", type=Path, help="JSON from time_keypoints.py")
    t.add_argument("--keypoint-ms", type=float)
    t.add_argument("--preprocessing-hardware", default="")
    t.add_argument("--preprocessing-clips", type=int)
    o = p.add_argument_group("locations (defaults under TSL_DATA_ROOT)")
    o.add_argument("--runs-root", type=Path)
    o.add_argument("--kp-dir", type=Path)
    o.add_argument("--logits-dir", type=Path)
    o.add_argument("--output-dir", type=Path)
    o.add_argument("--results-csv", type=Path, default=Path("results/runs.csv"))
    p.add_argument("--description", default=None)
    p.add_argument("--notes", default="")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args(argv)

    if args.split == "test" and not args.confirm_test:
        p.error("test inference runs once per final model per seed: add --confirm-test")
    if args.keypoint_timing:
        timing = json.loads(args.keypoint_timing.read_text())
        keypoint_ms, kp_hw, kp_clips = timing["mean_ms"], timing["hardware"], timing["n_clips"]
    else:
        keypoint_ms, kp_hw, kp_clips = (args.keypoint_ms, args.preprocessing_hardware,
                                        args.preprocessing_clips)
    if keypoint_ms is None or not kp_hw or not kp_clips:
        p.error("give --keypoint-timing, or --keypoint-ms with --preprocessing-hardware/-clips")

    cfg = tsl_config.load_config(args.config, args.overrides)
    manifest = tsl_data.MANIFEST_JSON
    runs_root = args.runs_root or tsl_config.data_root() / "checkpoints"
    kp_dir = args.kp_dir or tsl_config.keypoints_dir()
    logits_dir = args.logits_dir or tsl_config.logits_dir()
    prefix = run_prefix(PIPELINE, OWNER, args.seed, args.split)
    out_dir = args.output_dir or tsl_config.evaluation_dir() / f"{PIPELINE}_{OWNER}_seed{args.seed}"
    report_path = out_dir / f"{prefix}_metrics.json"
    val_report = out_dir / f"{run_prefix(PIPELINE, OWNER, args.seed, 'val')}_metrics.json"
    if args.split == "test" and not val_report.exists():
        p.error(f"score validation first: {val_report} not found")
    if report_path.exists():
        p.error(f"{report_path} exists; this split is already scored for this seed")

    device = pick_device(args.device or cfg.get("device"))
    model = Ensemble(cfg, args.seed, runs_root, device)
    print(f"[A] {model.name} seed {args.seed}: {model.parameters:,} parameters, "
          f"checkpoint {model.checkpoint_id[:12]}, {args.split} on {device}")

    logits, ids = infer(model, args.split, kp_dir)
    paths = export_logits(logits, ids, model.classes, manifest_path=manifest, split=args.split,
                          output_dir=logits_dir, pipeline=PIPELINE, owner=OWNER, seed=args.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    bench_path = out_dir / "benchmark.json"
    if bench_path.exists() and json.loads(bench_path.read_text())["checkpoint_id"] == model.checkpoint_id:
        print(f"[A] reusing {bench_path}")
    else:
        bench = measure_latency(Runner(model, kp_dir), manifest, hardware=args.hardware)
        write_json(bench_path, bench)
        print(f"[A] latency {bench['timing']['mean_ms']:.2f} ms/clip (batch 1) on {device}")

    report = score(
        manifest, paths["logits"], paths["video_ids"], paths["classes"],
        split=args.split, pipeline=PIPELINE, owner=OWNER, seed=args.seed,
        model_name=model.name, checkpoint_id=model.checkpoint_id,
        parameters=model.parameters, input_type="keypoints", views=1,
        test_run_count=args.test_run_count, test_run_note=args.test_run_note,
        benchmark_path=bench_path, keypoint_ms=keypoint_ms, crop_na="No RGB crops used",
        preprocessing_hardware=kp_hw, preprocessing_clips=kp_clips, final=True,
        validation_report_path=val_report if args.split == "test" else None,
    )
    run_id = save_result(report, report_path, args.results_csv,
                         description=args.description, notes=args.notes)
    m = report["metrics"]
    print(f"[A] {args.split} top1 {m['top1_pct']:.2f} top5 {m['top5_pct']:.2f} -> {report_path} "
          f"(run_id={run_id}, log {args.results_csv})")


if __name__ == "__main__":
    main()
