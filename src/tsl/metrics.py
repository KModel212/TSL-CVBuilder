"""Top-1/top-5 scoring and final-model evaluation reports (proposal 3.4)."""

import argparse
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import (
    PROTOCOL,
    file_sha256,
    fingerprint,
    load_manifest,
    prepare_manifest,
    read_json,
    split_samples,
    write_json,
)
from .logits import load_logits, run_prefix
from .results import save_result, summarize


def count_parameters(model):
    """Count all model parameters, including frozen parameters."""
    return sum(int(parameter.numel()) for parameter in model.parameters())


def measure_latency(runner, manifest_path, *, hardware, warmup=20):
    """Time one model on 100 validation clips; the caller owns the runner.

    The pipeline provides prepare(video_id), predict(inputs), synchronize(),
    batch_size, parameters, input_type, views, checkpoint_id, device and precision.
    Loading/preprocessing/input transfers happen in prepare, outside the timer.
    """
    if not hardware.strip() or type(warmup) is not int or warmup < 1:
        raise ValueError("Provide hardware and a positive warm-up count")
    for method in ("prepare", "predict", "synchronize"):
        if not callable(getattr(runner, method, None)):
            raise TypeError(f"Runner must implement {method}()")
    if type(runner.batch_size) is not int or runner.batch_size != 1:
        raise ValueError("Latency requires batch_size = 1")
    if type(runner.parameters) is not int or runner.parameters <= 0:
        raise ValueError("Runner parameters must be a positive integer")
    if runner.input_type not in ("keypoints", "rgb", "both"):
        raise ValueError("Invalid runner input_type")
    if type(runner.views) is not int or runner.views < 1:
        raise ValueError("Runner views must be a positive integer")
    for field in ("checkpoint_id", "device", "precision"):
        if (
            not isinstance(getattr(runner, field, None), str)
            or not getattr(runner, field).strip()
        ):
            raise ValueError(f"Runner must declare {field}")
    manifest = load_manifest(manifest_path)
    samples = split_samples(manifest, "val")
    if len(samples) < 100:
        raise ValueError("Latency requires at least 100 distinct validation clips")
    indices = np.linspace(0, len(samples) - 1, 100, dtype=int)
    video_ids = [samples[index]["video_id"] for index in indices]

    def predict_one(video_id):
        inputs = runner.prepare(video_id)
        runner.synchronize()
        start = time.perf_counter_ns()
        prediction = runner.predict(inputs)
        runner.synchronize()
        elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
        if tuple(getattr(prediction, "shape", ())) != (1, len(manifest["classes"])):
            raise ValueError("predict() must return logits with shape (1, C)")
        return elapsed_ms

    for i in range(warmup):
        predict_one(video_ids[i % 100])
    timings = np.asarray([predict_one(video_id) for video_id in video_ids])
    return {
        "protocol": PROTOCOL,
        "manifest_sha256": manifest["manifest_sha256"],
        "checkpoint_id": runner.checkpoint_id,
        "parameters": runner.parameters,
        "input_type": runner.input_type,
        "views": runner.views,
        "hardware": {
            "description": hardware,
            "device": runner.device,
            "precision": runner.precision,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "logical_cpus": os.cpu_count(),
            "runner_details": getattr(runner, "details", {}),
        },
        "timing": {
            "split": "val",
            "n_clips": 100,
            "batch_size": 1,
            "warmup_clips": warmup,
            "mean_ms": float(timings.mean()),
            "std_ms": float(timings.std(ddof=0)),
            "p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
            "per_clip_ms": timings.tolist(),
            "video_ids": video_ids,
            "scope": "prepared input to synchronized model output; excludes loading, preprocessing and input device transfer",
        },
    }


def metrics(logits, labels):
    """Calculate top-1/top-5 for finite float [N, C] logits and integer [N] labels."""
    logits = np.asarray(logits)
    labels = np.asarray(labels)
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] == 0:
        raise ValueError("logits must be a nonempty array with shape [N, C]")
    if not np.issubdtype(logits.dtype, np.floating) or not np.isfinite(logits).all():
        raise ValueError("logits must contain finite real floating-point values")
    if labels.ndim != 1:
        raise ValueError(
            "labels must have shape [N]; column labels [N, 1] are not supported"
        )
    if len(labels) != logits.shape[0]:
        raise ValueError("The number of labels must equal the number of logit rows")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must contain integer class indices")
    if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError("labels must be class indices between 0 and C - 1")
    # Stable descending sort resolves equal logits by canonical class index.
    ranking = np.argsort(-logits, axis=1, kind="stable")
    k = min(5, logits.shape[1])
    top1 = int(np.sum(ranking[:, 0] == labels))
    top5 = int(np.sum(np.any(ranking[:, :k] == labels[:, None], axis=1)))
    count = len(labels)
    return {
        "n_clips": count,
        "top1_correct": top1,
        "top5_correct": top5,
        "top1_pct": 100 * top1 / count,
        "top5_pct": 100 * top5 / count,
        "top5_k": k,
    }


def validate_final_report(report, manifest, validation_report_path=None):
    """Require a complete final result; return matching validation provenance."""
    missing = []
    if not manifest["audit"].get("official_split_verified"):
        missing.append("a confirmed official split")
    benchmark = report.get("benchmark")
    if benchmark is None:
        missing.append("--benchmark")
    else:
        hardware = benchmark.get("hardware", {})
        if not isinstance(hardware, dict) or any(
            not isinstance(hardware.get(key), str) or not hardware[key].strip()
            for key in ("description", "device", "precision")
        ):
            missing.append("benchmark hardware description, device and precision")
        timing = benchmark["timing"]
        ids = timing.get("video_ids")
        val_ids = {row["video_id"] for row in split_samples(manifest, "val")}
        if (
            timing.get("split") != "val"
            or not isinstance(ids, list)
            or len(ids) != 100
            or any(not isinstance(key, str) for key in ids)
            or len(set(ids)) != 100
            or not set(ids) <= val_ids
        ):
            missing.append("100 distinct validation video IDs in the benchmark")
        times = timing.get("per_clip_ms")
        if (
            not isinstance(times, list)
            or len(times) != 100
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
                for value in times
            )
        ):
            missing.append("100 finite positive per-clip benchmark measurements")
        elif not math.isclose(
            sum(times) / 100, timing["mean_ms"], rel_tol=1e-6, abs_tol=1e-9
        ):
            missing.append("a benchmark mean matching its per-clip measurements")
    preprocessing = report["preprocessing"]
    if preprocessing["keypoint_extraction_ms_per_clip"] is None and (
        report["input_type"] in ("keypoints", "both")
        or not preprocessing["keypoint_not_applicable_reason"]
    ):
        missing.append(
            "--keypoint-ms (or --keypoint-na for models that do not use keypoints)"
        )
    if (
        preprocessing["cropping_ms_per_clip"] is None
        and not preprocessing["crop_not_applicable_reason"]
    ):
        missing.append("--crop-ms or --crop-na REASON")
    if report["split"] == "test" and validation_report_path is None:
        missing.append("--validation-report for the same model/seed/checkpoint")
    if missing:
        raise ValueError("Final report is incomplete: " + "; ".join(missing))
    if report["split"] != "test":
        return None
    validation = read_json(validation_report_path)
    keys = (
        "protocol",
        "scorer_sha256",
        "manifest_sha256",
        "metadata_sha256",
        "pipeline",
        "owner",
        "seed",
        "model_name",
        "checkpoint_id",
        "parameters",
        "input_type",
        "views",
    )
    if (
        not isinstance(validation, dict)
        or validation.get("split") != "val"
        or any(validation.get(key) != report[key] for key in keys)
    ):
        raise ValueError(
            "Validation report does not match this model/seed/checkpoint/manifest/scorer"
        )
    values = validation.get("metrics", {})
    n_val = len(split_samples(manifest, "val"))
    if not isinstance(values, dict) or values.get("n_clips") != n_val:
        raise ValueError(
            "Validation report does not cover the complete validation split"
        )
    for name in ("top1", "top5"):
        count, percentage = values.get(name + "_correct"), values.get(name + "_pct")
        if (
            type(count) is not int
            or not 0 <= count <= n_val
            or isinstance(percentage, bool)
            or not isinstance(percentage, (int, float))
            or not math.isfinite(percentage)
            or not math.isclose(
                percentage, 100 * count / n_val, rel_tol=1e-9, abs_tol=1e-9
            )
        ):
            raise ValueError(
                "Validation report has invalid accuracy counts or percentages"
            )
    if values["top1_correct"] > values["top5_correct"]:
        raise ValueError("Validation top-1 correct count exceeds top-5")
    return {
        "report_path": str(validation_report_path),
        "report_sha256": file_sha256(validation_report_path),
        "report_fingerprint": fingerprint(validation),
        "metrics": values,
    }


def score(
    manifest_path,
    logits_path,
    video_ids_path,
    classes_path,
    *,
    split,
    pipeline,
    owner,
    seed,
    model_name,
    checkpoint_id,
    parameters,
    input_type,
    views=1,
    test_run_count=1,
    test_run_note="",
    benchmark_path=None,
    keypoint_ms=None,
    crop_ms=None,
    preprocessing_hardware="",
    preprocessing_clips=None,
    keypoint_na="",
    crop_na="",
    final=False,
    validation_report_path=None,
):
    manifest = load_manifest(manifest_path)
    run_prefix(pipeline, owner, seed, split)
    if not model_name.strip() or not checkpoint_id.strip():
        raise ValueError("model_name and checkpoint_id must be nonempty")
    if type(parameters) is not int or parameters <= 0:
        raise ValueError(
            "parameters must be a positive integer (all inference model parameters)"
        )
    if (
        input_type not in ("keypoints", "rgb", "both")
        or type(views) is not int
        or views < 1
    ):
        raise ValueError("Invalid input_type or views")
    if type(test_run_count) is not int or test_run_count < 1:
        raise ValueError("test_run_count must be a positive integer")
    if split == "test" and test_run_count > 1 and not test_run_note.strip():
        raise ValueError("Repeated test evaluation requires a test_run_note")
    if type(final) is not bool:
        raise ValueError("final must be a boolean")
    final = final or split == "test"
    if split != "test" and validation_report_path is not None:
        raise ValueError("validation_report_path is only used for test reports")
    for name, reason, measurement in (
        ("keypoint", keypoint_na, keypoint_ms),
        ("crop", crop_na, crop_ms),
    ):
        if not isinstance(reason, str) or (reason and not reason.strip()):
            raise ValueError(
                f"{name} N/A reason must be a nonempty string when supplied"
            )
        if reason and measurement is not None:
            raise ValueError(f"Provide either {name} time or an N/A reason, not both")
    if keypoint_na and input_type in ("keypoints", "both"):
        raise ValueError(
            "Keypoint extraction cannot be N/A for a model using keypoint inputs"
        )
    for name, value in (("keypoint_ms", keypoint_ms), ("crop_ms", crop_ms)):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and nonnegative")
    if (keypoint_ms is not None or crop_ms is not None) and (
        not preprocessing_hardware.strip()
        or type(preprocessing_clips) is not int
        or preprocessing_clips < 1
    ):
        raise ValueError(
            "Preprocessing measurements require hardware and a positive clip count"
        )
    aligned, samples = load_logits(
        logits_path, video_ids_path, classes_path, manifest=manifest, split=split
    )
    benchmark = read_json(benchmark_path) if benchmark_path else None
    if benchmark is not None:
        expected = {
            "protocol": PROTOCOL,
            "manifest_sha256": manifest["manifest_sha256"],
            "checkpoint_id": checkpoint_id,
            "parameters": parameters,
            "input_type": input_type,
            "views": views,
        }
        if any(benchmark.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "Benchmark does not match this manifest/checkpoint/parameters/input_type/views"
            )
        timing = benchmark.get("timing", {})
        if (
            timing.get("n_clips") != 100
            or timing.get("batch_size") != 1
            or timing.get("warmup_clips", 0) < 1
        ):
            raise ValueError("Benchmark must use 100 clips, batch size 1 and warm-up")
        mean = timing.get("mean_ms")
        if (
            isinstance(mean, bool)
            or not isinstance(mean, (int, float))
            or not math.isfinite(mean)
            or mean <= 0
        ):
            raise ValueError("Benchmark mean_ms must be finite and positive")
    report = {
        "protocol": PROTOCOL,
        "report_stage": "final" if final else "development",
        "scorer_sha256": fingerprint(
            {
                name: Path(__file__).with_name(name).read_text(encoding="utf-8")
                for name in ("data.py", "logits.py", "metrics.py")
            }
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest["manifest_sha256"],
        "metadata_sha256": manifest["metadata_sha256"],
        "pipeline": pipeline,
        "owner": owner,
        "seed": seed,
        "split": split,
        "model_name": model_name,
        "checkpoint_id": checkpoint_id,
        "parameters": parameters,
        "input_type": input_type,
        "views": views,
        "test_run_count": test_run_count if split == "test" else None,
        "test_run_note": test_run_note if split == "test" else None,
        "metrics": metrics(aligned, [row["label"] for row in samples]),
        "prediction_sha256": {
            "logits": file_sha256(logits_path),
            "video_ids": file_sha256(video_ids_path),
            "classes": file_sha256(classes_path),
        },
        "dataset_audit": manifest["audit"],
        "benchmark": benchmark,
        "validation": None,
        "preprocessing": {
            "keypoint_extraction_ms_per_clip": keypoint_ms,
            "cropping_ms_per_clip": crop_ms,
            "keypoint_not_applicable_reason": keypoint_na.strip() or None,
            "crop_not_applicable_reason": crop_na.strip() or None,
            "hardware": preprocessing_hardware or None,
            "n_clips": preprocessing_clips,
        },
    }
    if final:
        report["validation"] = validate_final_report(
            report, manifest, validation_report_path
        )
    return report


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parser():
    root = argparse.ArgumentParser(
        description="Shared TSL scoring protocol (proposal section 3.4)"
    )
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Freeze class order, IDs and supplied splits; audit inventory"
    )
    prepare.add_argument(
        "--metadata", type=Path, default=Path("data/tsl_one_s_dataset.json")
    )
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--videos-dir", type=Path)

    evaluate = commands.add_parser(
        "score", help="Validate saved logits and calculate top-1/top-5"
    )
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--logits", type=Path, required=True)
    evaluate.add_argument(
        "--video-ids", type=Path, help="Defaults to sibling <prefix>_video_ids.json"
    )
    evaluate.add_argument(
        "--classes", type=Path, help="Defaults to sibling <prefix>_classes.json"
    )
    evaluate.add_argument("--split", choices=("val", "test"), required=True)
    evaluate.add_argument("--pipeline", required=True)
    evaluate.add_argument("--owner", required=True)
    evaluate.add_argument("--seed", type=int, required=True)
    evaluate.add_argument(
        "--model-name", required=True, help="Same architecture/config name across seeds"
    )
    evaluate.add_argument(
        "--checkpoint-id",
        required=True,
        help="Checkpoint SHA-256, also used in benchmark report",
    )
    evaluate.add_argument("--parameters", type=positive_integer, required=True)
    evaluate.add_argument(
        "--input-type", choices=("keypoints", "rgb", "both"), required=True
    )
    evaluate.add_argument("--views", type=positive_integer, default=1)
    evaluate.add_argument("--test-run-count", type=positive_integer, default=1)
    evaluate.add_argument("--test-run-note", default="")
    evaluate.add_argument("--benchmark", type=Path)
    evaluate.add_argument(
        "--final",
        action="store_true",
        help="Require complete final measurements; always enabled for test",
    )
    evaluate.add_argument(
        "--validation-report",
        type=Path,
        help="Required for test: matching validation metrics JSON",
    )
    keypoint_group = evaluate.add_mutually_exclusive_group()
    keypoint_group.add_argument(
        "--keypoint-ms",
        type=float,
        help="Separately measured mean extraction time per raw clip",
    )
    keypoint_group.add_argument(
        "--keypoint-na",
        default="",
        metavar="REASON",
        help="Explain why keypoint extraction is not used",
    )
    crop_group = evaluate.add_mutually_exclusive_group()
    crop_group.add_argument(
        "--crop-ms",
        type=float,
        help="Separately measured mean cropping time per raw clip",
    )
    crop_group.add_argument(
        "--crop-na",
        default="",
        metavar="REASON",
        help="Explain why cropping is not used",
    )
    evaluate.add_argument("--preprocessing-hardware", default="")
    evaluate.add_argument("--preprocessing-clips", type=positive_integer)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument(
        "--results-csv",
        type=Path,
        default=Path("results/runs.csv"),
        help="Automatically upsert this run into the existing CSV schema",
    )
    evaluate.add_argument(
        "--description", help="What changed; defaults to model name for a new run"
    )
    evaluate.add_argument(
        "--notes", default="", help="Additional notes stored in the CSV"
    )

    aggregate = commands.add_parser(
        "summarize", help="Mean and population SD across distinct seeds"
    )
    aggregate.add_argument("reports", nargs="+", type=Path)
    aggregate.add_argument("--output", type=Path, required=True)
    return root


def show_audit(audit):
    print("Split counts:", audit["split_counts"])
    if audit.get("official_split_verified"):
        print("Official signer-independent split: CONFIRMED")
        print("Confirmation:", audit["split_verification_source"])
    else:
        print("Official signer-independent split: NOT VERIFIED for this metadata")
    # Older manifests used 'signer_prefix_overlap' for this filename observation.
    overlaps = audit.get(
        "filename_prefix_overlap", audit.get("signer_prefix_overlap", {})
    )
    if overlaps:
        print(
            f"INFO: {len(overlaps)} filename prefixes occur across splits; "
            "membership follows the shared manifest; signer separation is per sign."
        )
    inventory = audit["video_inventory"]
    if inventory is not None:
        for key in ("missing_video_ids", "unlisted_video_ids", "duplicate_video_stems"):
            if inventory[key]:
                print(f"WARNING: {key}: {inventory[key]}")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_manifest(args.metadata, args.manifest, args.videos_dir)
            show_audit(result["audit"])
            print("Manifest:", args.manifest, result["manifest_sha256"])
            return 0
        if args.command == "score":
            prefix = run_prefix(args.pipeline, args.owner, args.seed, args.split)
            output = args.output_dir / f"{prefix}_metrics.json"
            if args.logits.name.endswith("_logits.npy"):
                stem = args.logits.name[: -len("_logits.npy")]
            elif args.video_ids is None or args.classes is None:
                raise ValueError(
                    "Use <prefix>_logits.npy or provide --video-ids and --classes"
                )
            else:
                stem = args.logits.stem
            result = score(
                args.manifest,
                args.logits,
                args.video_ids or args.logits.with_name(f"{stem}_video_ids.json"),
                args.classes or args.logits.with_name(f"{stem}_classes.json"),
                split=args.split,
                pipeline=args.pipeline,
                owner=args.owner,
                seed=args.seed,
                model_name=args.model_name,
                checkpoint_id=args.checkpoint_id,
                parameters=args.parameters,
                input_type=args.input_type,
                views=args.views,
                test_run_count=args.test_run_count,
                test_run_note=args.test_run_note,
                benchmark_path=args.benchmark,
                keypoint_ms=args.keypoint_ms,
                crop_ms=args.crop_ms,
                preprocessing_hardware=args.preprocessing_hardware,
                preprocessing_clips=args.preprocessing_clips,
                keypoint_na=args.keypoint_na,
                crop_na=args.crop_na,
                final=args.final,
                validation_report_path=args.validation_report,
            )
            show_audit(result["dataset_audit"])
            print(json.dumps(result["metrics"], indent=2))
            if result["benchmark"] is None:
                print(
                    "Latency: NOT MEASURED; attach --benchmark for a complete final result"
                )
            if (
                args.keypoint_ms is None
                and args.crop_ms is None
                and not (args.keypoint_na and args.crop_na)
            ):
                print(
                    "Preprocessing time: NOT MEASURED; report extraction/cropping separately when applicable"
                )
            run_id = save_result(
                result,
                output,
                args.results_csv,
                description=args.description,
                notes=args.notes,
            )
            print("Saved:", output)
            print("Updated results log:", args.results_csv, "run_id=" + run_id)
            return 0
        else:
            output = args.output
            result = summarize(args.reports)
            print(
                json.dumps(
                    {key: result[key] for key in ("n_seeds", "top1_pct", "top5_pct")},
                    indent=2,
                )
            )
            if not result["three_seed_target_met"]:
                print("NOTE: fewer than 3 seeds; report the actual seed count")
        if output.exists():
            raise ValueError(
                f"Output already exists: {output}; use a new output directory/path"
            )
        write_json(output, result)
        print("Saved:", output)
        return 0
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        ImportError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
