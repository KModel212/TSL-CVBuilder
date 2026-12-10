# TSL-CVBuilder

Thai isolated sign recognition on TSL-ONE-S raw video. Three pipelines, one shared split and scoring.
The team report is [docs/proposal.md](docs/proposal.md) (also as [Word](docs/proposal.docx)). Current ownership,
implementation status and agreed workflow are documented below.

| Pipeline | Folder | Owner |
|---|---|---|
| A: multi-stream ST-GCN (skeleton) | `pipelines/a_stgcn/` | @NoHaxJustTuL (Member 1) |
| B: RGB video model (cancelled 2026-12-09) | `pipelines/b_rgb/` | @KModel212 (Member 2) |
| C: light real-time keypoint model | `pipelines/c_light/` | @Denchanon (Member 3) |

These are GitHub usernames. Use the username without `@` as the scoring artifact
owner token, for example `--owner KModel212` or `--owner Denchanon`.

## Documentation and implementation status

- This README defines current ownership, repository layout and workflow.
- [Scoring guide](docs/scoring.md): current scoring rules, commands, final-report
  requirements, automatic logging and validation provenance locking.
- [Data checks](docs/data_check.md): inventory mismatches and split confirmation.
- [Team report](docs/proposal.md) (Word copy: [proposal.docx](docs/proposal.docx)):
  the 7 Dec proposal, rewritten on 9 Dec as the final report with the same
  section numbers: what was done, results log and member findings. Keep the two
  files in sync. The detailed rules stay in the guides above.

Shared scoring is implemented in `src/tsl/{data,logits,metrics,results}.py`.
MediaPipe extraction, shared keypoint preparation, environment/data paths, YAML
config loading, the shared training helpers (`src/tsl/training.py`: seeding,
`last.pt` resume, `best.pt` on validation) and the browser demo are implemented.
Pipeline A (ST-GCN) is implemented end to end; see
[pipelines/a_stgcn/README.md](pipelines/a_stgcn/README.md). Pipeline C (light
keypoint model) is implemented end to end; see
[pipelines/c_light/README.md](pipelines/c_light/README.md). In the browser demo
you can pick Pipeline C or the distilled student CKD, each with its trained weights.
Pipeline B was cancelled on 2026-12-09 because RGB accuracy was too low: its
R3D-18 baseline reached 64.96% validation top-1 and was never run on test. Its
experiments stay recorded in [pipelines/b_rgb/README.md](pipelines/b_rgb/README.md).
The crop/trim jobs and the native Python webcam demo remain scaffolds where
marked TODO. Launcher notebooks are setup templates for the training entry points.
The final stage distils Pipeline A (teacher) into Pipeline C (student): the
distilled student `CKD` reaches 85.43% ± 0.91 test top-1 against C's 83.47%, at
the same size and speed ([fusion/README.md](fusion/README.md)). Fusing A + C is
not started. The final weights of A (PyTorch, 4 streams × 3 seeds) and CKD (ONNX,
3 seeds) are published in `models/`; see [models/a_stgcn/README.md](models/a_stgcn/README.md)
and [models/ckd/README.md](models/ckd/README.md).

## Layout

```
src/tsl/        shared: config, split (data.py), keypoints, metrics, logits, results, training (resume)
data/           versioned split metadata; local private inputs/outputs are ignored
preprocess/     run once: MediaPipe extraction, upper-body crops, rest-pose trimming
pipelines/      one folder per owner: model.py, dataset.py, train.py
fusion/         final stage: A -> C distillation (done), A + C fusion (not started)
models/         published final weights: a_stgcn/ (A, best.pt), ckd/ (CKD, ONNX)
demo/           planned native Python webcam app (scaffold)
web/            implemented browser demo; C or CKD, picked in the page
configs/        one YAML per pipeline (starting values are [GUESS])
notebooks/      Colab / Kaggle launchers (clone, install, set data root, run train)
results/        runs.csv: one row per kept run
docs/           team report (proposal.md / .docx), data check notes and scoring guide
```

## Setup

```bash
pip install -e ".[skeleton,dev]"   # A / C
pip install -e ".[rgb]"            # B (cancelled; kept as a record)
pip install -e ".[demo]"           # live-demo dependencies
pip install -e ".[preprocess]"     # implemented MediaPipe extraction
pip install -e ".[web]"            # implemented browser demo
cp .env.example .env               # set TSL_DATA_ROOT
```

Python >= 3.10. The launchers in `notebooks/` provide Colab/Kaggle setup templates.
Pipeline A trains with `python -m pipelines.a_stgcn.train` and Pipeline C with
`python -m pipelines.c_light.train`; the distilled student uses
`python -m fusion.distill`. Pipeline B is cancelled. Copy `.env.example` to `.env` on Windows using your editor or
`Copy-Item .env.example .env`.

The current scoring CLI uses explicit paths and does not load `.env` or expand
`TSL_DATA_ROOT` automatically. The shared config module loads `.env` for data paths and
`tsl.config.load_config(path, ["key=value", ...])` loads a pipeline YAML with
command-line overrides. The scoring CLI does not call that loader.

## Web demo

A browser page laid out like a sign-language lesson. Pick a word from the dataset on the left, and an example clip of that sign plays next to your webcam so you can copy it. Pipeline C or CKD (C distilled from A) predicts live from the webcam. The page shows top-1 / top-5, and MediaPipe time and model time in the status bar. The prediction does not depend on the chosen word. The camera view draws your skeleton (upper-body pose and both hands) from the server's MediaPipe landmarks, the same ones the models get, so it trails the video by about one round trip; untick "Skeleton" to hide it.

```bash
pip install -e ".[web]"
brew install ffmpeg                # or apt install ffmpeg: needed to play the example clips
uvicorn web.app:app --reload       # open http://localhost:8000, pick a word, press Start
```

The page opens on CKD (`"default": true` in `web/models.json`) unless you picked a model before, which the page remembers. The Model dropdown at the top (or keys `1` / `2`) switches between C and CKD without restarting the server; with only one entry in `web/models.json` it is hidden.
`←` / `→` change the word, `R` replays the example and `/` focuses the word search. Words are grouped by category (the topic code in the video ID, e.g. `25` = sports in `01_25_0918`), in the dataset's own order within each category; the dropdown under the search box shows one category. The ไทย / EN button (or `L`) switches word names between Thai and English, in the list and the prediction panel. Thai names are display-only, from [web/glosses_th.json](web/glosses_th.json); the model, labels and logits keep the dataset's English glosses. The example can be slowed to 0.5× or 0.75× and is mirrored by default, so the signer's hands are on the same side as your mirrored camera image.

**Example clips** ([web/reference.py](web/reference.py)):
- They come from the **train split only**. Validation and test videos are never shown.
- They are read from `TSL_VIDEOS_DIR`, otherwise `$TSL_DATA_ROOT/raw/`, otherwise `./TSL-ONE-S/`.
- TSL-ONE-S videos are MPEG-4 Part 2, which browsers can't play. Each clip is transcoded to H.264 with `ffmpeg` (on `PATH`, or `TSL_FFMPEG`) the first time it is opened. It is then cached in `TSL_MODEL_CACHE/reference/` (default `~/.cache/tsl/reference/`), outside the repo.
- These are private signer videos. The server sends them only to a browser on the same machine (`/api/reference/...` answers 403 for other hosts). Do not set `TSL_WEB_SHARE_CLIPS=1` or expose the server publicly, and never commit or share the cache.
The first run downloads the MediaPipe model file to `TSL_MODEL_CACHE` (default `~/.cache/tsl/`, set in `.env`; shared with extraction).

**Models** are registered in [web/models.json](web/models.json). C uses its trained checkpoint `$TSL_DATA_ROOT/checkpoints/c_light_v2/best.onnx` (backend `c_light`, needs `pip install -e ".[light]"` for ONNX Runtime). CKD uses the same `c_light` backend with [models/ckd/ckd_a70_t2_seed0.onnx](models/ckd/), which ships in the repo, so it works without `TSL_DATA_ROOT`. Seed 0 ties seed 2 for best validation top-1 (83.33); it was not picked by test score. A and B were mocks and are off the page; add an entry back to show a model again. Without the checkpoint, C reports a load error in the page: set `TSL_DATA_ROOT`.
- `input`: `keypoints` (A, C) or `rgb` (B, upper-body crop).
- `config`: the pipeline YAML; `frames`, `joints` (A, C) and `size` (B) are read from it.
- `backend`: a class from `BACKENDS` in [web/predictor.py](web/predictor.py), `mock` or `torch` (`TorchPredictor` is still a template). Other fields such as `checkpoint` go to its constructor.
- Class order = `tsl.data.classes()`, following the shared evaluation manifest.
  With no local manifest, the loader uses source JSON gloss order; obtain the
  shared manifest before official evaluation. Logits always include their actual
  output gloss order so the scorer can align columns.

**Predicts only while you sign** ([web/activity.py](web/activity.py)): signing starts when a hand's wrist rises above a line half a shoulder width below the shoulders for 3 frames in a row, and ends after 0.6 s with no raised hand. Between signs the page shows "Raise your hands to sign" and keeps the last result dimmed as "Last sign". When a sign ends, one final prediction covers the whole sign. The threshold comes from TSL-ONE-S keypoints: the highest wrist is at shoulder level mid-sign (median) and about 0.5 to 0.7 shoulder widths lower at rest. Untick "Wait for signing" to predict all the time, as before. Without working MediaPipe the gate is off.

**How a clip is built:** the server keeps the last 2.5 s of webcam frames and runs MediaPipe Holistic on each frame once. Each model then gets `frames` samples spread evenly over that window:
- keypoints: `(T, J, 4)`: `tsl.keypoints.prepare()` on every frame of the window, then resampled to `T`;
- rgb: `(T, size, size, 3)` upper-body crops.

**Same extractor as training:** the web demo uses [src/tsl/mediapipe_holistic.py](src/tsl/mediapipe_holistic.py) and `prepare()` from [src/tsl/keypoints.py](src/tsl/keypoints.py). [web/keypoints.py](web/keypoints.py) only wraps them for a live stream and holds the upper-body crop, which `preprocess/crop_upper_body.py` should import.

Frames stay on the machine running the server: the browser sends JPEGs over the WebSocket `/ws/predict` and nothing is saved.

**Public, serverless version:** [browser_demo/](browser_demo/README.md) builds the same page as a static site that runs MediaPipe and the CKD model in the visitor's browser, with only the `data/preview_demo/` clips as examples. It can be hosted for free on a Hugging Face Static Space.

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
split membership, class indices and clip order. It is committed to Git, so every
clone has the same file (`manifest_sha256` `5feed9c1…2f5b39047`); `tests/test_data.py`
fails if it changes. Do not regenerate a separate manifest for each model or edit
one by hand.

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
logit exports, latency measurement and seed summaries. Distillation (A into C)
is in [fusion/README.md](fusion/README.md); fusion (A + C) is not started yet.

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
