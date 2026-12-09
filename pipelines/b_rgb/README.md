# Pipeline B — RGB baseline (KModel212)

This implementation uses torchvision R3D-18, with optional MC3-18 or
R(2+1)D-18. VideoMAE from the original proposal is not implemented. The default
configuration fine-tunes Kinetics-400 weights at 16 frames / 112 pixels.
The completed baseline experiment and its validation results are recorded below.

## Experiment progress (9 December 2026)

The R3D-18 RGB baseline was trained in Colab for all 25 epochs using
`colab_b_rgb.ipynb`: Kinetics-pretrained weights, 16 frames at 112 px,
seed 0, batch size 4 with gradient accumulation 4, on a Tesla T4.
Run name: `b_rgb_r3d18_colab_seed0`.

| Checkpoint | Epoch | Validation Top-1 | Validation Top-5 |
| --- | --- | --- | --- |
| `best.pt` | 23 | **64.96% (304/468)** | **89.74% (420/468)** |
| `last.pt` | 25 | 63.25% | 90.81% |

These values come from the saved notebook outputs. The best checkpoint was
selected by validation Top-1, and its scores were confirmed by the subsequent
shared validation evaluation on all 468 validation clips across 184 classes.
Last-checkpoint scores come from the final epoch log. These are single-seed
validation results; no test result is reported.

### Additional checkpoint readout

A user-supplied Colab screenshot shows the following saved checkpoint metrics:

| Checkpoint | Recorded epoch | Validation Top-1 | Validation Top-5 | Train loss |
| --- | --- | --- | --- | --- |
| `best.pt` | 8 | 52.56% | 88.03% | 1.7952 |
| `last.pt` | 7 | 48.50% | 84.83% | 2.0316 |

The screenshot does not identify the run, architecture or configuration, so
these values are recorded separately from the completed R3D-18 baseline above.
They are checkpoint-history readouts, not a newly exported evaluation report.
The best checkpoint records a later epoch than the last checkpoint; the reason
has not been verified. No completed training budget or test result is inferred
from this readout.

### Current direction

RGB validation accuracy remains unsatisfactory for the project's intended use.
The team is considering discontinuing further RGB development and excluding
Pipeline B from a future ensemble. This is a pending decision, not a confirmed
removal. Keep the recorded experiments as baselines. No ensemble comparison has
established whether RGB helps or hurts; fusion and distillation remain deferred.
The separate VideoMAE v2 candidate has no verified measured accuracy gains yet.

Run commands from the repository root. Install `pip install -e ".[rgb,dev]"`.
On this Windows checkout, `.venv\Scripts\python.exe` has the dependencies;
the first `python` on PATH may point to an unrelated MSYS installation.

## Inspect and try the local videos

```powershell
.\.venv\Scripts\python.exe -m pipelines.b_rgb.train --mode audit --videos-dir "C:\coding\Chula\TSL-CVBuilder\TSL-ONE-S\TSL-ONE-S" --output-dir data/b_rgb_checks
.\.venv\Scripts\python.exe -m pipelines.b_rgb.train --mode smoke --videos-dir "C:\coding\Chula\TSL-CVBuilder\TSL-ONE-S\TSL-ONE-S" --allow-missing-train --output-dir data/b_rgb_checks
```

Audit reads filenames, not test video frames. It checks all three official
splits against the existing `data/manifests/evaluation-confirmed.json`.
Smoke runs a forward/backward optimizer step on two actual training clips with
random weights. It saves `smoke.json`, not a trained checkpoint, accuracy report,
benchmark or row in `results/runs.csv`.

There are four known missing training files (see `docs/data_check.md`). Training
fails unless `--allow-missing-train` explicitly allows recording and excluding
them. This produces 3,323 usable training clips. Neither validation nor test may
drop missing files. Unlisted videos are never relabeled or used.

## Train

```powershell
.\.venv\Scripts\python.exe -m pipelines.b_rgb.train --config configs/b_rgb.yaml --videos-dir "TSL-ONE-S/TSL-ONE-S" --allow-missing-train
```

The default private run directory is `data/checkpoints/b_rgb_r3d18_seed0/`.
It contains `inventory.json`, `history.json`, `last.pt` and `best.pt`.
`best.pt` is selected by full-validation top-1 only. No test frames are read.
The first fresh pretrained run downloads public model weights into the standard
torch cache. It never uploads videos or frames.

Rerun the same command to resume `last.pt` at the next epoch. Model, optimizer,
warm-up/cosine scheduler, AMP scaler, epoch, history, Python/NumPy/torch/CUDA RNGs
and training-loader generator state are restored. Configuration, manifest,
head class order and omitted training files must match. Change `run_name` in a
copied YAML to start a different experiment. Do not reuse a completed run folder
with changed settings. Checkpoints contain optimizer/RNG pickle state: load
only trusted local files.

CLI overrides: `--epochs`, `--batch-size`, `--workers`, `--seed`, `--frames`,
`--size`, `--no-pretrained`, `--device cpu|cuda|auto`, `--threads`.
The epoch count is part of the cosine schedule and cannot change on resume.
CPU is supported for checking functionality; full training should use a GPU.
AMP is enabled only on CUDA. The last partial gradient-accumulation group is
scaled by its actual batch count.

## Inputs and demo status

Each clip is decoded sequentially. Uniform sampling covers the whole video;
training jitters one frame per temporal bin. Short videos repeat frames.
All frames use the same full-frame aspect-preserving resize and black padding,
then Kinetics mean/std normalization. Inputs are `[B, 3, T, H, W]`; outputs are
raw logits in the checkpoint's saved manifest gloss order. Frames are never
flipped. Corrupt, empty or truncated videos raise an error.

This baseline does **not** use keypoints, upper-body crops or rest-pose trimming.
There is no MediaPipe extraction to time. Resize/padding and decode are outside
model-only latency. A final report records explicit N/A reasons for keypoint
extraction and cropping; it does not claim zero end-to-end preprocessing time.
The existing web registry remains mock-only. Its upper-body crops differ from
this baseline, so do not register this checkpoint as a working web model until
the web path supports the same full-frame preprocessing.

## Validation, benchmark and final test

Use a separate private evaluation directory for each selected checkpoint.
The evaluator exports raw logits plus actual clip/class sidecars with
`tsl.logits.export_logits`, scores with `tsl.metrics.score`, and persists/logs
with `tsl.results.save_result`. Do not append another CSV row manually.

For a complete report, benchmark first on 100 distinct validation clips after
20 warm-up clips. Supply your actual hardware description:

```powershell
.\.venv\Scripts\python.exe -m pipelines.b_rgb.evaluate --checkpoint data/checkpoints/b_rgb_r3d18_seed0/best.pt --videos-dir TSL-ONE-S/TSL-ONE-S --output-dir data/evaluation/b_rgb_r3d18_seed0 --benchmark-only --hardware "REPLACE with actual CPU/GPU description"
.\.venv\Scripts\python.exe -m pipelines.b_rgb.evaluate --checkpoint data/checkpoints/b_rgb_r3d18_seed0/best.pt --videos-dir TSL-ONE-S/TSL-ONE-S --output-dir data/evaluation/b_rgb_r3d18_seed0 --benchmark data/evaluation/b_rgb_r3d18_seed0/benchmark.json
```

For development validation only, omit the benchmark. If adding measurements to
an already saved report, use the shared scoring CLI with a new report output
directory; existing reports cannot be overwritten with different content.
The benchmark uses batch 1 / float32, with input transfer, decode and resizing
outside the model timer. Evaluation also uses float32 regardless of training AMP.

Only after choosing the final model/settings on validation, run test explicitly:

```powershell
.\.venv\Scripts\python.exe -m pipelines.b_rgb.evaluate --checkpoint data/checkpoints/b_rgb_r3d18_seed0/best.pt --videos-dir TSL-ONE-S/TSL-ONE-S --output-dir data/evaluation/b_rgb_r3d18_seed0 --split test --final-test --benchmark data/evaluation/b_rgb_r3d18_seed0/benchmark.json --validation-report data/evaluation/b_rgb_r3d18_seed0/B_KModel212_seed0_val_metrics.json
```

This checks validation provenance and benchmark completeness before reading any
test frames. Keep the validation exports in the same evaluation directory.
Completed exports are reused on reruns, including re-logging the same report;
this is not new inference. An inference marker prevents accidental retries
after interrupted/partial exports. Inspect failures before retrying; additional
test inference must be disclosed through the shared scoring CLI's
`--test-run-count` and `--test-run-note`. Do not bypass the marker to hide a run.

Final test results lock their saved validation report as described in
[the scoring guide](../../docs/scoring.md). For three seeds, train/evaluate
separately and summarize with the shared CLI. This baseline makes no claim of
globally unseen-signer evaluation: the official split is disjoint per sign.

## Kaggle GPU run

The self-contained launcher is `notebooks/kaggle_b_rgb.ipynb`. Regenerate it
after any pipeline source change with `python -m notebooks.build_kaggle_b`;
the notebook embeds an explicit source allowlist and the team's existing shared
manifest. It does not clone an older GitHub commit or upgrade Kaggle's CUDA
packages. It requires a GPU, trains one seed, benchmarks validation and exports
validation only. Test inference is never part of this launcher.

Build a **local** RGB cache with the same all-frame letterbox transform:

```powershell
.\.venv\Scripts\python.exe -m pipelines.b_rgb.prepare_cache --videos-dir TSL-ONE-S/TSL-ONE-S --output-dir data/rgb-cache-112 --allow-missing-train
```

The default cache includes 3,323 train and 468 validation clips and excludes
test. It stores every resized RGB frame in `.npz` files so training-time temporal
jitter matches the raw loader exactly. The metadata binds the cache to manifest,
resolution, transform, source-video hashes and output hashes; an interrupted
cache build resumes after checking completed files. Use `--rgb-cache PATH`
instead of `--videos-dir PATH` in the train/evaluate CLIs to consume it.

RGB caches still contain recognizable signers and are **not anonymized**.
Preparation is local only; uploading them requires explicit authorization under
the repository's signer-frame restriction. If authorized, keep the cache dataset,
notebook and all outputs private. The launcher supports an attached cache
directory or the archive `tsl-rgb-cache-112.zip`. It verifies checksums and the
exact shared manifest before training, writes outputs under
`/kaggle/working/tsl-pipeline-b/`, and can resume from an attached private previous
output by setting `RESUME_DIR` to the folder containing matching `last.pt` and
`best.pt`. Keep configuration and epoch budget identical when resuming.

## Colab with Google Drive

Upload [colab_b_rgb.ipynb](../../notebooks/colab_b_rgb.ipynb) to Colab, select a GPU
runtime, mount Drive with its first code cell, and set `DATA_SOURCE` to your private
Drive ZIP or dataset folder. `DRIVE_OUTPUT_ROOT` selects the persistent output
folder. Example: `/content/drive/MyDrive/TSL-ONE-S.zip`. Both original MP4 inputs
and this pipeline's `.npz` RGB caches are supported; nested archive folders work.
The notebook carries the exact pipeline sources and existing shared manifest.
It does not depend on uncommitted changes reaching GitHub.

The staging helper copies only manifest train/validation files into the VM;
ZIPs are copied locally first to avoid random Drive I/O. Cache hashes, manifest,
resolution and missing validation files are checked. Only the four documented
missing training IDs may be explicitly omitted. Nothing displays signer frames.

Checkpoints and history are written directly to Drive every completed epoch.
After reconnecting, rerun the notebook with the same input/output paths and
identical settings to resume `last.pt`; an unfinished epoch repeats. A different
config/source snapshot requires a different `RUN_NAME`. The default GPU run
uses 25 epochs, batch 4, accumulation 4, 16 frames and 112px. Set `ALLOW_CPU=True`
only for an intentional CPU run. Validation export and model-only benchmarking
use the shared scoring/results functions; no test inference is included.

Regenerate the self-contained notebook after changing its sources:

```powershell
.\.venv\Scripts\python.exe -m notebooks.build_colab_b
```

`notebooks/colab_launcher.ipynb` is the earlier generic setup template; the new
Pipeline B launcher is separate. Keep all Drive inputs, notebook outputs and
checkpoints private. The notebook contains no videos, signer frames or credentials.

## V2: VideoMAE and supplied-skeleton RGB crop

[colab_b_rgb_v2.ipynb](../../notebooks/colab_b_rgb_v2.ipynb) is a separate candidate
for higher validation accuracy. Set two private Drive paths: `DATA_SOURCE` for
the **original MP4/ZIP**, and `KEYPOINT_SOURCE` for the supplied
`mediapipe-keypoints-2026-12-07.zip`. Do not use v1's 112px cache as the RGB source.
Use a GPU runtime. The default run name differs from v1, so checkpoints and reports
remain separate. No measured accuracy improvement is claimed before training.

Read [the 13-paper review and experiment plan](../../docs/rgb_v2_research.md).
This candidate uses VideoMAE-Base Kinetics-400 pretrained at a pinned revision,
16 frames / 224px, stable pose-guided signer crops, layer-wise learning-rate
decay, mild clip-consistent color augmentation, AMP and gradient checkpointing.
It is heavier than v1; it is not an optimization for CPU training. Pose only
guides image preprocessing; classification remains RGB-only, without A/C fusion.

The provided cache is checked against the shared MediaPipe model/layout, RGB
dimensions and decoded frame counts. Shared keypoint `prepare()` and web crop
helpers are reused. Crop caches lock raw-video, skeleton and crop hashes plus
config, manifest and crop-code provenance. Validation samples are never dropped.
Fallback crops are counted. Crops stay on the VM; checkpoints/reports go to Drive.

V2 reuses the existing B checkpoint/resume/training loop through explicit model,
dataset and optimizer factories. Existing R3D-18 commands keep their defaults.
Validation exports, counts, latency and CSV logging still use `tsl` shared APIs.
V2 exports development validation only: provided keypoint extraction duration is
unknown and cannot be marked N/A when used for cropping. Complete extraction
measurements are still needed before any final test report under `docs/scoring.md`.

```powershell
.\.venv\Scripts\python.exe -m notebooks.build_colab_b_v2
```

For local development install `pip install -e ".[rgb-v2,dev]"`. The Colab launcher
only installs the model dependency, preserving Colab's torch/torchvision stack.
Keep `RUN_NAME`, configuration, source and preprocessing unchanged to resume.
Use distinct run/cache names for the full-frame ablation and signer-crop run.
