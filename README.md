# TSL-CVBuilder

Thai isolated sign recognition on TSL-ONE-S raw video. Three pipelines, one shared split and scoring.
The original plan is [docs/proposal.docx](docs/proposal.docx). Current ownership,
implementation status and agreed workflow are documented below.

| Pipeline | Folder | Owner |
|---|---|---|
| A: multi-stream ST-GCN (skeleton) | `pipelines/a_stgcn/` | @NoHaxJustTuL (Member 1) |
| B: RGB video model | `pipelines/b_rgb/` | @KModel212 (Member 2) |
| C: light real-time keypoint model | `pipelines/c_light/` | @Denchanon (Member 3) |

These are GitHub usernames. Use the username without `@` as the scoring artifact
owner token, for example `--owner KModel212` or `--owner Denchanon`.

## Documentation and implementation status

- This README defines current ownership, repository layout and workflow.
- [Scoring guide](docs/scoring.md): current scoring rules, commands, final-report
  requirements, automatic logging and validation provenance locking.
- [Data checks](docs/data_check.md): inventory mismatches and split confirmation.
- [Original proposal](docs/proposal.docx): planning reference. Later agreed
  clarifications are recorded in the Markdown guides rather than rewriting the
  original document.

Shared scoring is implemented in `src/tsl/{data,logits,metrics,results}.py`.
MediaPipe extraction, shared keypoint preparation, environment/data paths, YAML
config loading, the shared training helpers (`src/tsl/training.py`: seeding,
`last.pt` resume, `best.pt` on validation) and the browser demo are implemented.
Pipeline A (ST-GCN) is implemented end to end; see
[pipelines/a_stgcn/README.md](pipelines/a_stgcn/README.md). Registered browser
models are still mocks; pipelines B and C, crop/trim jobs and the native Python
webcam demo remain scaffolds where marked TODO. Launcher notebooks are setup
templates for the training entry points.
Fusion and distillation are deferred.

## Layout

```
src/tsl/        shared: config, split (data.py), keypoints, metrics, logits, results, training (resume)
data/           versioned split metadata; local private inputs/outputs are ignored
preprocess/     run once: MediaPipe extraction, upper-body crops, rest-pose trimming
pipelines/      one folder per owner: model.py, dataset.py, train.py
fusion/         reserved for later work; outside the current scoring scope
demo/           planned native Python webcam app (scaffold)
web/            implemented browser demo; models are mocks until checkpoints exist
configs/        one YAML per pipeline (starting values are [GUESS])
notebooks/      Colab / Kaggle launchers (clone, install, set data root, run train)
results/        runs.csv: one row per kept run
docs/           proposal, data check notes and scoring guide
```

## Setup

```bash
pip install -e ".[skeleton,dev]"   # A / C
pip install -e ".[rgb]"            # B
pip install -e ".[demo]"           # live-demo dependencies
pip install -e ".[preprocess]"     # implemented MediaPipe extraction
pip install -e ".[web]"            # implemented browser demo
cp .env.example .env               # set TSL_DATA_ROOT
```

Python >= 3.10. The launchers in `notebooks/` provide Colab/Kaggle setup templates.
Pipeline A trains with `python -m pipelines.a_stgcn.train`; B and C training
commands become usable after their TODO implementations are completed. Copy `.env.example` to `.env` on Windows using your editor or
`Copy-Item .env.example .env`.

The current scoring CLI uses explicit paths and does not load `.env` or expand
`TSL_DATA_ROOT` automatically. The shared config module loads `.env` for data paths and
`tsl.config.load_config(path, ["key=value", ...])` loads a pipeline YAML with
command-line overrides. The scoring CLI does not call that loader.

## Web demo

A browser page that runs pipelines A / B / C live from the webcam. It shows top-1 / top-5, a history of recognised words, and MediaPipe time and model time per model, separately.

```bash
pip install -e ".[web]"
uvicorn web.app:app --reload       # open http://localhost:8000, press Start
```

Switch models with the dropdown or keys `1` / `2` / `3` (= A / B / C), without restarting the server.
The first run downloads the MediaPipe model file to `TSL_MODEL_CACHE` (default `~/.cache/tsl/`, set in `.env`; shared with extraction).

**Models** are registered in [web/models.json](web/models.json). All three are `mock` until the pipelines have checkpoints.
- `input`: `keypoints` (A, C) or `rgb` (B, upper-body crop).
- `config`: the pipeline YAML; `frames`, `joints` (A, C) and `size` (B) are read from it.
- `backend`: a class from `BACKENDS` in [web/predictor.py](web/predictor.py), `mock` or `torch` (`TorchPredictor` is still a template). Other fields such as `checkpoint` go to its constructor.
- Class order = `tsl.data.classes()`, following the shared evaluation manifest.
  With no local manifest, the loader uses source JSON gloss order; obtain the
  shared manifest before official evaluation. Logits always include their actual
  output gloss order so the scorer can align columns.

**How a clip is built:** the server keeps the last 2.5 s of webcam frames and runs MediaPipe Holistic on each frame once. Each model then gets `frames` samples spread evenly over that window:
- keypoints: `(T, J, 4)`: `tsl.keypoints.prepare()` on every frame of the window, then resampled to `T`;
- rgb: `(T, size, size, 3)` upper-body crops.

**Same extractor as training:** the web demo uses [src/tsl/mediapipe_holistic.py](src/tsl/mediapipe_holistic.py) and `prepare()` from [src/tsl/keypoints.py](src/tsl/keypoints.py). [web/keypoints.py](web/keypoints.py) only wraps them for a live stream and holds the upper-body crop, which `preprocess/crop_upper_body.py` should import.

Frames stay on the machine running the server: the browser sends JPEGs over the WebSocket `/ws/predict` and nothing is saved.

## Data

`data/tsl_one_s_dataset.json` (labels + confirmed official signer-independent split) is versioned in the repo. Private inputs and outputs live under `TSL_DATA_ROOT` and stay out of Git:

```
raw/                  original MP4s (private Google Drive only)
keypoints/mediapipe/  <video_id>.npy with per-point confidence
crops/                upper-body frames, 256 px short side
checkpoints/<run>/    last.pt (auto-resume), best.pt (chosen on val)
manifests/            frozen evaluation manifest shared by all pipelines
logits/               <pipeline>_<owner>_seed<n>_{val,test}_logits.npy and sidecars
evaluation/           per-seed metrics, timing reports and seed summaries
```

`data/tsl_one_s_dataset.json` is the source metadata used to create the shared
manifest. All pipelines use **`data/manifests/evaluation-confirmed.json`** for
split membership, class indices and clip order. That runtime artifact is ignored
by Git: obtain the team's shared copy after cloning, or have the data lead create
it once as described in the scoring guide. Do not regenerate a separate manifest
for each model or edit one by hand.

- Raw videos: team-only Google Drive. Never public GitHub, public links, or public Kaggle.
- Kaggle: a **private** dataset with caches only.
- Signers' faces are visible: no frames in public slides without checking the owner's terms.

## Rules

- Use `data/manifests/evaluation-confirmed.json`, generated from the confirmed
  assignments in `data/tsl_one_s_dataset.json`:
  3,327 train / 468 val / 357 test, unchanged.
  This was confirmed by the user on 7 December 2026; filename prefixes are not
  used to reconstruct splits. The official guarantee is signer-disjointness
  **per sign**: signer prefixes overlap across different glosses. Do not describe
  results as globally unseen-signer evaluation. See [data checks](docs/data_check.md).
- Tune on validation only. Run test inference once per final model per seed;
  disclose additional inference runs. Re-scoring saved logits is not new inference.
- Report top-1, top-5, ms/clip (batch 1, after warm-up, hardware noted), params.

## Shared evaluation (proposal 3.4)

See the [scoring guide](docs/scoring.md) for per-model top-1/top-5 scoring,
logit exports, latency measurement and seed summaries. Fusion and distillation
are deferred.

Test scoring automatically requires a complete final report, including a
matching validation report, benchmark and applicable preprocessing times.
Successful scoring CLI commands update `results/runs.csv` automatically, merging
validation and test results for the same model/seed/checkpoint. In pipeline code,
`score(...)` computes a report; `save_result(...)` saves it and updates the CSV.
Final test results lock the row to the saved validation report. See
[validation provenance locking](docs/scoring.md#validation-provenance-lock)
before re-logging results after final test.

```sh
python -m tsl.metrics --help
```

## Workflow

Short branches, PR to `main`. Changes to `src/tsl/` need one review from someone else (see `CODEOWNERS`).
You can merge changes to your own pipeline folder yourself.
