"""Save score reports, update the shared runs CSV and summarize training seeds."""

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .data import PROTOCOL, fingerprint, read_json, write_json

RUN_COLUMNS = (
    "date",
    "who",
    "pipeline",
    "input",
    "what_changed",
    "seeds",
    "val_top1",
    "test_top1",
    "test_top5",
    "ms_per_clip",
    "hardware",
    "params",
    "notes",
)


def _validation_fingerprint(report):
    """Read the validation binding, recovering older reports only from verified bytes."""
    validation = report["validation"]
    pinned = validation.get("report_fingerprint")
    if pinned is not None:
        if (
            not isinstance(pinned, str)
            or len(pinned) != 64
            or any(char not in "0123456789abcdef" for char in pinned)
        ):
            raise ValueError("Invalid validation report fingerprint")
        return pinned
    source_path = validation.get("report_path")
    if not source_path:
        raise ValueError(
            "Older test report has no validation fingerprint or source path"
        )
    try:
        contents = Path(source_path).read_bytes()
    except OSError as error:
        raise ValueError(
            "Restore the original validation report to re-log this older test report"
        ) from error
    if hashlib.sha256(contents).hexdigest() != validation.get("report_sha256"):
        raise ValueError("The older test report's validation source has changed")
    source = json.loads(contents.decode("utf-8-sig"))
    if (
        not isinstance(source, dict)
        or source.get("split") != "val"
        or source.get("metrics") != validation.get("metrics")
    ):
        raise ValueError("The older test report does not match its validation source")
    return fingerprint(source)


def log_run(report, csv_path="results/runs.csv", *, description=None, notes=""):
    """Upsert one model/seed/checkpoint, merging validation and final test scores.

    Final test results pin the exact validation report. Later validation logs
    must match it and cannot replace final scores, dates or latency metadata.
    Preserve manual rows; serialize writers and replace the CSV atomically.
    """
    if report.get("protocol") != PROTOCOL or report.get("split") not in ("val", "test"):
        raise ValueError("Expected a per-model score report")
    if report["split"] == "test" and (
        report.get("report_stage") != "final" or report.get("validation") is None
    ):
        raise ValueError(
            "Logging test results requires a final report with matching validation results"
        )
    identity = {
        key: report[key]
        for key in (
            "pipeline",
            "owner",
            "model_name",
            "seed",
            "checkpoint_id",
            "manifest_sha256",
            "scorer_sha256",
            "parameters",
            "input_type",
            "views",
        )
    }
    run_id = fingerprint(identity)
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError(
            f"Results log is locked: {lock_path}; retry when the other writer finishes"
        ) from error
    temporary_path = None
    try:
        with os.fdopen(lock_fd, "w", encoding="utf-8") as lock:
            lock.write(str(os.getpid()))
        rows = []
        if path.exists():
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if (
                    reader.fieldnames is not None
                    and tuple(reader.fieldnames) != RUN_COLUMNS
                ):
                    raise ValueError(
                        "Results CSV header does not match results/runs.csv"
                    )
                rows = list(reader)
                if any(
                    set(row) != set(RUN_COLUMNS)
                    or any(value is None for value in row.values())
                    for row in rows
                ):
                    raise ValueError("Results CSV contains malformed rows")
        matches = []
        for index, row in enumerate(rows):
            try:
                details = json.loads(row["notes"])
            except (ValueError, TypeError):
                continue
            if isinstance(details, dict) and details.get("run_id") == run_id:
                matches.append(index)
        if len(matches) > 1:
            raise ValueError(
                "Results CSV contains duplicate rows for this model/checkpoint"
            )
        index = matches[0] if matches else len(rows)
        row = dict(rows[index]) if matches else dict.fromkeys(RUN_COLUMNS, "")
        details = (
            json.loads(row["notes"])
            if matches
            else {"run_id": run_id, **identity, "reports": {}}
        )
        reports = details.get("reports")
        if not isinstance(reports, dict):
            raise TypeError("Results CSV has invalid report provenance")
        has_final_test = (
            bool(reports.get("test"))
            or row["test_top1"] != ""
            or row["test_top5"] != ""
        )
        pinned = details.get("validation_report_fingerprint")
        frozen_validation = report["split"] == "val" and has_final_test
        if frozen_validation:
            if pinned is None:
                raise ValueError(
                    "Older final CSV row has no validation binding; re-log its original final test report first"
                )
            if fingerprint(report) != pinned:
                raise ValueError(
                    "Validation is locked by final test results; re-log the same saved validation report or use a distinct model/configuration run"
                )
        elif report["split"] == "test":
            expected = _validation_fingerprint(report)
            if pinned is not None and pinned != expected:
                raise ValueError(
                    "Final test results cannot switch to a different validation report for this run"
                )
            existing_validation = reports.get("val")
            if existing_validation is not None and (
                not isinstance(existing_validation, dict)
                or existing_validation.get("report_sha256") != expected
            ):
                raise ValueError(
                    "Final test validation report differs from the validation already logged for this run"
                )
            details["validation_report_fingerprint"] = expected
        if not frozen_validation:
            row.update(
                {
                    "date": report["created_at_utc"][:10],
                    "who": report["owner"],
                    "pipeline": report["pipeline"],
                    "input": report["input_type"],
                    "what_changed": row["what_changed"] or report["model_name"],
                    "seeds": str(report["seed"]),
                    "params": str(report["parameters"]),
                }
            )
            if report["split"] == "val":
                row["val_top1"] = str(report["metrics"]["top1_pct"])
            else:
                row["val_top1"] = str(report["validation"]["metrics"]["top1_pct"])
                row["test_top1"] = str(report["metrics"]["top1_pct"])
                row["test_top5"] = str(report["metrics"]["top5_pct"])
            benchmark = report.get("benchmark")
            if benchmark is not None:
                row["ms_per_clip"] = str(benchmark["timing"]["mean_ms"])
                row["hardware"] = json.dumps(
                    benchmark["hardware"], ensure_ascii=False, sort_keys=True
                )
        if description is not None:
            row["what_changed"] = description
        if not frozen_validation or "val" not in reports:
            reports[report["split"]] = {
                "report_sha256": fingerprint(report),
                "stage": report["report_stage"],
                "preprocessing": report["preprocessing"],
                "test_run_count": report["test_run_count"],
                "test_run_note": report["test_run_note"],
            }
        if report.get("validation") is not None:
            details["validation_report_sha256"] = report["validation"]["report_sha256"]
        if notes:
            details["user_notes"] = notes
        row["notes"] = json.dumps(
            details, ensure_ascii=False, sort_keys=True, allow_nan=False
        )
        if matches:
            rows[index] = row
        else:
            rows.append(row)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=RUN_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
        return run_id
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        lock_path.unlink(missing_ok=True)


def save_result(
    report, output_path, csv_path="results/runs.csv", *, description=None, notes=""
):
    """Save a score report and upsert its run; retry safely after a CSV failure.

    An existing report with identical content (apart from creation time) may be
    re-logged without new inference. Keep its original timestamp and hashes.
    """
    path = Path(output_path)
    if path.exists():
        existing = read_json(path)
        existing_content = {
            key: value for key, value in existing.items() if key != "created_at_utc"
        }
        new_content = {
            key: value for key, value in report.items() if key != "created_at_utc"
        }
        if existing_content != new_content:
            raise ValueError(f"A different report already exists: {path}")
        report = existing
    else:
        write_json(path, report)
    return log_run(report, csv_path, description=description, notes=notes)


def summarize(paths):
    reports = [read_json(path) for path in paths]
    if not reports:
        raise ValueError("No score reports supplied")
    reference = reports[0]
    keys = (
        "protocol",
        "scorer_sha256",
        "manifest_sha256",
        "pipeline",
        "owner",
        "split",
        "model_name",
        "parameters",
        "input_type",
        "views",
    )
    if reference.get("protocol") != PROTOCOL or "metrics" not in reference:
        raise ValueError("Expected score reports")
    if any(
        any(report.get(key) != reference[key] for key in keys) for report in reports
    ):
        raise ValueError(
            "Seed reports must describe the same model configuration, split and manifest"
        )
    seeds = [report["seed"] for report in reports]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicate seeds in summary")
    if len({report["metrics"]["n_clips"] for report in reports}) != 1:
        raise ValueError("Seed reports have different clip counts")
    result = {key: reference[key] for key in keys}
    result.update(
        {
            "n_seeds": len(seeds),
            "seeds": sorted(seeds),
            "three_seed_target_met": len(seeds) >= 3,
            "n_clips": reference["metrics"]["n_clips"],
            "std_definition": "population standard deviation (ddof=0)",
            "dataset_audit": reference["dataset_audit"],
            "reports": [str(path) for path in paths],
        }
    )
    for name in ("top1_pct", "top5_pct"):
        values = np.asarray(
            [report["metrics"][name] for report in reports], dtype=float
        )
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 100)):
            raise ValueError("Invalid accuracy in score report")
        result[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return result
