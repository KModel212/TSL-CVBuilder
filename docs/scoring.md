# 3.4 Scoring rules (everyone follows these)

Score each pipeline's model independently using the existing shared modules:

| Existing file | Responsibility |
| --- | --- |
| `src/tsl/data.py` | Metadata, class mapping, split manifests and JSON helpers |
| `src/tsl/logits.py` | Validate, align, save and load one model's logits |
| `src/tsl/metrics.py` | Top-1/top-5, parameter count, batch-one latency and scoring CLI |
| `src/tsl/results.py` | Save reports, update the shared runs CSV and summarize seeds |

This is the current implementation guide for proposal section 3.4 and the later
agreed clarifications. The team report ([proposal.md](proposal.md), Word copy
[proposal.docx](proposal.docx)) summarizes the plan and final results.
Current GitHub owners are listed in [README](../README.md): @NoHaxJustTuL owns
Pipeline A (Member 1), @KModel212 owns Pipeline B (Member 2; cancelled on
2026-12-09) and @Denchanon owns Pipeline C (Member 3). Use `NoHaxJustTuL`,
`KModel212` and `Denchanon` without `@` as their scoring owner tokens. The
distilled student is scored as pipeline `CKD` with owner `NoHaxJustTuL`.

Distillation of A into C is done ([fusion/README.md](../fusion/README.md));
fusing A + C is not started. Every pipeline uses the same
**`data/manifests/evaluation-confirmed.json`** for split membership, class indices
and clip order: 3,327 train / 468 validation / 357 test. It is generated from
`data/tsl_one_s_dataset.json`, the versioned source metadata. Filename prefixes
are not used to construct a replacement split. The official guarantee is
signer-disjointness per sign; it does not imply globally unseen signers across
different glosses.

Run all commands from the repository root after following the
[project setup](../README.md#setup). Example output paths use `data/` as the
private data root; replace those paths with your actual private mount when needed.
The versioned metadata remains at `data/tsl_one_s_dataset.json`.
The scoring CLI does not read `.env` or expand `TSL_DATA_ROOT`; pass actual filesystem
paths. Source metadata paths stay relative to the checkout unless specified
otherwise.

```sh
python -m tsl.metrics --help
```

The manifest is committed to Git at `data/manifests/evaluation-confirmed.json`, so
every clone already has it; do not run `prepare` again. Its `manifest_sha256` is
`5feed9c1c75075738d93dbbceeb456586a61a4f87c42554598555462f5b39047`, and
`tests/test_data.py` pins that value. For the record, it was created once with:

```sh
python -m tsl.metrics prepare --metadata data/tsl_one_s_dataset.json --videos-dir data/raw --manifest data/manifests/evaluation-confirmed.json
```

Use your actual raw-video directory for `--videos-dir`, for example
`TSL-ONE-S/TSL-ONE-S`. Class indices follow source JSON gloss order;
canonical clip order is ascending `video_id`. `tsl.data.classes()` and the default
`load_split()` now use the shared manifest for the web/training APIs as well.
Older externally trained checkpoints with gloss-ID-sorted heads must export their
actual stored gloss mapping; do not relabel their columns using a new mapping.
Missing videos are reported without
silently changing the split. See [data checks](data_check.md).

Because the shared manifest already exists, skip preparation. The command refuses to
overwrite it. Changing inventory-audit options can change the manifest hash even
when split membership is unchanged, so members should not generate separate
copies independently.

The user's signer-independent confirmation is bound to the confirmed metadata
content. Earlier manifests remain historical records; use the newly generated
confirmed manifest consistently. If metadata changes, create a new manifest and
have the split confirmed again. Do not edit manifest contents by hand.

## Save predictions

Collect raw logits `[N, 184]` together with the actual video-ID row order and the
checkpoint's actual output-column gloss order. Then call the helper from your
existing pipeline training/inference code:

```python
from tsl.logits import export_logits

paths = export_logits(
    logits, video_ids, class_names_in_output_order,
    manifest_path="data/manifests/evaluation-confirmed.json",
    split="val", output_dir="data/logits",
    pipeline="C", owner="Denchanon", seed=42,
)
```

The helper aligns rows/columns and saves
`C_Denchanon_seed42_val_logits.npy` plus `_video_ids.json` and `_classes.json`
sidecars. Every split clip and class must appear exactly once. Missing IDs,
duplicates, NaN and infinity are rejected. Export test predictions separately
with `split="test"` for final models. `tsl.logits.load_logits` loads exports with
the same alignment checks.

## Calculate scores

Replace the checkpoint hash and parameter count with actual values (`1` below
is only a placeholder):

```sh
python -m tsl.metrics score --manifest data/manifests/evaluation-confirmed.json --logits data/logits/C_Denchanon_seed42_val_logits.npy --split val --pipeline C --owner Denchanon --seed 42 --model-name C_gru_baseline --checkpoint-id REPLACE_WITH_CHECKPOINT_SHA256 --parameters 1 --input-type keypoints --output-dir data/evaluation/C_Denchanon_seed42
```

The command saves a per-model metrics JSON with top-1/top-5 correct counts,
percentages, model details and data audit, then automatically updates
`results/runs.csv`. It requires every manifest split ID;
low-confidence clips stay in the denominator. Ties select the lower canonical
class index. Use `--video-ids` / `--classes` for custom sidecar filenames.

When calling `tsl.metrics.metrics(logits, labels)` directly from a pipeline,
provide finite floating-point logits shaped `[N, C]` and integer labels shaped
`[N]`, with `N > 0`, `C > 0`, and every label in `0..C-1`. Column labels `[N, 1]`,
unequal row counts, empty inputs, invalid label indices and NaN/infinity raise
`ValueError` before ranking. Inputs are never silently broadcast or flattened.

Tune all settings on validation only. Run test inference once per final model
per seed. For additional runs, disclose `--test-run-count` and `--test-run-note`.
One clip on the 357-clip test set is about 0.28 percentage points.

## Final reports are checked automatically

Validation scoring defaults to `report_stage: "development"`, allowing
accuracy-only work. Add `--final` to require a complete validation result.
**Every `--split test` report is final automatically**; there is no option to
bypass final checks for test results.

A final report requires:

1. A manifest for the confirmed official split.
2. A matching `--benchmark`: batch size 1, warm-up, 100 distinct validation IDs,
   100 finite positive per-clip measurements and a consistent mean. Hardware
   description, device and precision must be present.
3. For each preprocessing step, a measured time or an explicit N/A reason:
   `--keypoint-ms` or `--keypoint-na REASON`, and `--crop-ms` or
   `--crop-na REASON`. Models using `keypoints` or `both` must supply keypoint
   extraction time. Measured steps also require `--preprocessing-hardware` and
   `--preprocessing-clips`.
4. For test, `--validation-report PATH`: the validation metrics JSON from the same
   model, seed, checkpoint, manifest and scorer implementation. The complete
   validation split and its accuracy counts are checked before accepting it.

Incomplete final commands exit with an error before saving a new report or
changing the results log. N/A must describe an unused step, not an unmeasured
step. For example, a keypoint-only model can use `--crop-na "No RGB crops used"`.

First score validation with the current code, then score test. Below, replace
the checkpoint hash, parameter count, extraction time and hardware with real
measurements; the numeric values are placeholders:

```sh
python -m tsl.metrics score --manifest data/manifests/evaluation-confirmed.json --logits data/logits/C_Denchanon_seed42_test_logits.npy --split test --pipeline C --owner Denchanon --seed 42 --model-name C_gru_baseline --checkpoint-id REPLACE_WITH_CHECKPOINT_SHA256 --parameters 1 --input-type keypoints --benchmark data/evaluation/C_Denchanon_seed42/benchmark.json --validation-report data/evaluation/C_Denchanon_seed42/C_Denchanon_seed42_val_metrics.json --keypoint-ms 1 --crop-na "No RGB crops used" --preprocessing-hardware "REPLACE with actual extractor hardware" --preprocessing-clips 100 --output-dir data/evaluation/C_Denchanon_seed42
```

Legacy validation reports from a different scorer fingerprint must be regenerated
from their saved logits. This recalculates metrics without running test inference
again. The report stores the matching validation metrics and source report hash.

## Measure speed and size from pipeline code

`tsl.metrics.count_parameters(model)` counts all PyTorch-style model parameters,
including frozen parameters. `tsl.data.file_sha256(checkpoint_path)` calculates
the selected checkpoint identifier.

Use `tsl.metrics.measure_latency(runner, manifest_path, hardware="actual hardware")`
from the existing pipeline code. The runner supplies:

- `prepare(video_id)`: load/preprocess/transfer one clip outside the model timer.
- `predict(inputs)`: run the selected model in evaluation/inference mode and
  return `[1, C]` logits. Include all views/internal streams of that model.
- `synchronize()`: wait for accelerator completion; a no-op on CPU and
  `torch.cuda.synchronize(device)` on CUDA.
- `batch_size = 1`, `parameters`, `input_type` (`keypoints`, `rgb`, `both`),
  `views`, `checkpoint_id`, `device`, `precision`, and optional `details`.

The helper warms up on 20 clips by default, then times 100 distinct validation
clips. It reports mean, standard deviation, median and p95 in ms/clip, with
hardware/device/precision details. The pipeline owns and cleans up its runner.

Save the returned dictionary with `tsl.data.write_json` and pass its path through
`score --benchmark PATH`. The scorer checks that checkpoint, manifest, parameter
count, input type and views match. Without a benchmark, only development
validation reports are accepted, with `benchmark: null`.

Report keypoint extraction/cropping separately using `--keypoint-ms`, `--crop-ms`,
`--preprocessing-hardware` and `--preprocessing-clips`. These measurements must
come from raw clips, not cache reads. Model timing excludes loading, preprocessing
and device transfer; it is not end-to-end webcam latency.

## Summarize seeds and record results

Use three seeds where affordable, or disclose the actual smaller count:

```sh
python -m tsl.metrics summarize data/evaluation/C_seed42/C_Denchanon_seed42_test_metrics.json data/evaluation/C_seed43/C_Denchanon_seed43_test_metrics.json data/evaluation/C_seed44/C_Denchanon_seed44_test_metrics.json --output data/evaluation/C_test_summary.json
```

Adjust paths to your actual reports. Reports must use the same model name,
scoring implementation, manifest, split, parameter count, input type and views.
The command reports mean and population standard deviation (`ddof=0`) and rejects
duplicate seeds. It summarizes scores without combining predictions.

Keep manifests, logits, checkpoints and evaluation reports on the private data
root; only `data/tsl_one_s_dataset.json` is tracked under `data/`.

## Automatic results log

Every successful `score` command updates `results/runs.csv` using its existing
header. Use `--results-csv PATH` to select another log, `--description` for what
changed, and `--notes` for extra context. The command returns an error if logging
fails, so a successful exit means both the report and the log were saved.

There is one row per model/owner/seed/checkpoint/configuration. Validation fills
`val_top1`; final test fills `test_top1` and `test_top5` on the same row. Test can
also create the row using its required validation report. Latency, hardware and
parameter count are populated automatically when available. Different models,
seeds, checkpoints, manifests, views or scorer versions use separate rows.

The `notes` cell stores structured JSON with the run ID, model/checkpoint and
manifest identifiers, per-split report fingerprints, preprocessing details,
repeat-test declarations and optional user notes. CSV dates use the report's UTC
date. Existing manual rows are preserved; automatic rows are recognized by their
run ID. Re-scoring the same saved predictions updates the row instead of adding
a duplicate. A development validation update without a benchmark does not clear
stored test scores or an existing measured latency. After final test is logged,
the validation provenance lock below applies.

CSV writers use a short-lived lock and atomic replacement. If another writer is
active, retry after it finishes. If a transient logging failure occurs after JSON
was saved, rerun the same command to recover without new inference; an identical
report reuses the original timestamp. A provenance conflict requires the bound
validation report or a genuinely different configuration, rather than retrying
the conflicting update. A JSON report may remain after a rejected CSV update;
the existing CSV stays unchanged and the command returns an error. Different
report content at an existing output path is rejected. If a process was forcibly
terminated while holding a lock, confirm it
has stopped before removing that log's `.lock` file and retrying.

From existing pipeline code, `score(...)` computes and validates a report; call
`save_result` to persist it and update the log:

```python
from tsl.metrics import score
from tsl.results import save_result

report = score(...)  # Supply the same arguments as the scoring API/CLI.
save_result(
    report,
    "data/evaluation/C_Denchanon_seed42/C_Denchanon_seed42_val_metrics.json",
    "results/runs.csv",
    description="Describe this model configuration",
)
```

`summarize` creates an aggregate JSON but does not add another CSV row: each
individual seed is already logged as a kept run.

### Validation provenance lock

A final test report records the canonical fingerprint of its complete validation
report, in addition to the source file hash and validation metrics. The first
test log pins that fingerprint in the CSV row. If validation is already logged,
it must match the validation used by test. A later test log cannot switch that
run to another validation report.

After the lock is set, changed validation reports are rejected before replacing
the CSV. This includes changes to predictions, accuracy, model metadata,
preprocessing, benchmark or creation timestamp. Re-log the same saved validation
report instead; repeating the original scoring command at its original output
path reuses its saved timestamp. Identical validation re-logs preserve the final
row's scores, date, latency, hardware and existing report provenance. Explicit
descriptive notes may still be updated.

Test may be logged before a standalone validation CSV row because its matching
validation report is required. The same saved validation can be logged afterward
without changing the final row's performance fields.

Older test reports without the fingerprint can establish the lock only when the
original validation file is available and its exact bytes match the recorded
source hash. Older final CSV rows reject validation updates until the original
test report is re-logged and the binding is verified. Conflicting or unverifiable
history is rejected rather than guessing a new binding.

Evaluation configuration changes must use a distinct `--model-name` or checkpoint
and follow the validation-only selection and repeated-test disclosure rules.

## Implementation reference

The flow for one model is:

```text
data/tsl_one_s_dataset.json -> shared manifest
model inference -> raw logits + actual video/class order -> aligned export
shared manifest + exported predictions -> score report
reports for the same model across seeds -> mean and population SD
```

### `src/tsl/data.py`

| Function or constant | Purpose |
| --- | --- |
| `read_json` / `write_json` | Read UTF-8 JSON, accepting a BOM; write readable JSON with non-finite JSON values rejected. Writing creates parent directories as needed. |
| `fingerprint` | SHA-256 of canonical JSON content; ignores object key order and file formatting while preserving array order. |
| `file_sha256` | SHA-256 of the exact bytes of a checkpoint or other artifact. |
| `string_list` | Require a nonempty list of unique nonempty strings, used for video IDs and glosses. |
| `SPLITS` / `PROTOCOL` | Supported split names and the scoring artifact format identifier. |
| Confirmation constants | Record the metadata-content hash and the user's confirmation of its signer-independent split. They are not an automated identity audit. |
| `prepare_manifest` | Parse all glosses/instances, reject duplicate IDs and invalid splits, freeze class/clip order, record source hashes and optionally audit video inventory. Preserve all metadata entries and refuse to overwrite an existing manifest. |
| `load_manifest` | Verify protocol, manifest hash, unique classes/IDs, valid labels and nonempty train/validation/test splits. |
| `split_samples` | Return a split's sample rows in canonical ascending video-ID order. |
| `classes` / `load_split` / `Clip` | Preserve the upstream web/training metadata API while using shared-manifest class indices and membership. Without the runtime manifest, source JSON order is the fallback. `available` can filter cache-preview/training data, but final scoring still requires the complete manifest split. |
| `gloss_id` | Parse the numeric gloss suffix for metadata inspection; it does not define scoring class order. |

The inventory audit lists missing, unlisted and duplicate video stems. It does
not decode videos, repair files or skip metadata entries. Filename-prefix
observations do not establish signer identities.

### `src/tsl/logits.py`

| Function | Purpose |
| --- | --- |
| `align_logits` | Check the floating-point array shape, finite values, complete split IDs and exact class set. Reorder rows by video ID and columns by gloss to match the manifest. |
| `export_logits` | Align one model's predictions, then save the `.npy` logits and JSON ID/class sidecars. Existing exports are not silently overwritten. |
| `load_logits` | Read `.npy` with `allow_pickle=False`, load its sidecars and run the same alignment checks before returning logits and canonical sample rows. |
| `run_prefix` | Validate pipeline/owner tokens, nonnegative seed and val/test split; build the shared artifact filename prefix. |

Alignment does not apply softmax, combine models or change logit values. The
caller must supply the checkpoint's real output mapping and actual inference
row order; the helper cannot infer them from a bare numeric array.

### `src/tsl/metrics.py`

| Function | Purpose |
| --- | --- |
| `metrics` | Validate `[N, C]` logits and `[N]` labels, then count top-1/top-5 correct predictions and convert counts to percentages. Equal logits prefer the lower class index. If `C < 5`, use `min(5, C)` and record that value as `top5_k`. |
| `count_parameters` | Sum `numel()` over a PyTorch-style model's parameters, including frozen parameters. |
| `measure_latency` | Use a pipeline-provided runner to warm up and time 100 distinct validation clips at batch size 1, synchronizing accelerator work. Return timing and model/hardware metadata without taking ownership of the runner. |
| `score` | Load aligned predictions, calculate accuracy, and return a development/final report. Test is always final; final checks require benchmark, applicable preprocessing measurements and matching validation provenance. |
| `validate_final_report` | Check final report completeness, benchmark hardware and per-clip measurements, preprocessing applicability, and matching validation for test. Return validation metrics plus its source hash and canonical report fingerprint. |
| `positive_integer` / `parser` | Define and validate CLI arguments for `prepare`, `score` and `summarize`. |
| `show_audit` | Display split confirmation and inventory findings; filename-prefix overlap is informational. |
| `main` | Dispatch CLI commands; successful scoring saves the JSON and updates the CSV. Return exit code 0 on success or 2 for handled input/logging errors. |

The accuracy formula is `100 * correct / N`; `N` is the full evaluated split.
The scorer fingerprint covers `data.py`, `logits.py` and `metrics.py`. Benchmark
attachment requires matching manifest, checkpoint, parameter count, input type
and views. Missing timing/preprocessing fields are allowed only in development
validation reports; final reports require measurements or documented N/A steps.

### `src/tsl/results.py`

`summarize` reads score reports for one model configuration, rejects duplicate
seeds or mismatched scoring metadata and clip counts, then calculates the mean
and population standard deviation of top-1/top-5 percentages. It records the
actual seed count and whether the three-seed target was met. It does not combine
predictions or average timings across hardware.

`log_run` updates the existing CSV schema using a stable run ID, preserving manual
rows and merging val/test into one run. Final test pins its validation fingerprint;
later conflicting validation/test logs are rejected, while identical validation
re-logs preserve final performance fields. `save_result` persists a report and
calls `log_run`, including safe retry behavior for transient CSV failures.

### Repository changes

| File | Change |
| --- | --- |
| `data/tsl_one_s_dataset.json` | Moved from the repository root; metadata content is unchanged. |
| `.gitignore` | Allow the versioned metadata under `data/` while ignoring private inputs, caches, model files and evaluation outputs. |
| `pyproject.toml` | Declare NumPy >= 1.24 and map the installed `tsl-evaluate` command to `tsl.metrics:main`. |
| `AGENTS.md` | Point the shared split rule to the relocated metadata file. |
| `README.md` | Describe the current layout, confirmed split and scoring entry point; link to this guide. |
| `docs/data_check.md` | Record the four missing and four unlisted files and the user's split confirmation. |
| `docs/scoring.md` | Keep usage instructions and this implementation reference in English. |

This table records the change that first added shared scoring; it is kept as
history. At that time fusion and distillation were deferred and the web demo
used mock models. Current status is in the [README](../README.md). Upstream tests are preserved; no separate
evaluation package, adapter directory or scoring test suite is introduced.
