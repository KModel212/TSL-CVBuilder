# TSL-CVBuilder

Thai isolated sign recognition on TSL-ONE-S raw video. Three pipelines, one shared split and scoring.
Plan and owners: [docs/proposal.docx](docs/proposal.docx).

| Pipeline | Folder | Owner |
|---|---|---|
| A: multi-stream ST-GCN (skeleton) | `pipelines/a_stgcn/` | NoHaxJustTuL |
| B: RGB video model | `pipelines/b_rgb/` | Member 2 (TODO) |
| C: light real-time keypoint model | `pipelines/c_light/` | Member 3 (TODO) |

## Layout

```
src/tsl/        shared: config, split (data.py), keypoints, metrics, logits, results, training (resume)
preprocess/     run once: MediaPipe extraction, upper-body crops, rest-pose trimming
pipelines/      one folder per owner: model.py, dataset.py, train.py
fusion/         A+B fusion, teacher probabilities for distillation
demo/           webcam sliding-window app (runs Pipeline C)
web/            browser demo: live webcam, switch between models A / B / C
configs/        one YAML per pipeline (starting values are [GUESS])
notebooks/      Colab / Kaggle launchers (clone, install, set data root, run train)
results/        runs.csv: one row per kept run
docs/           proposal, data check notes
```

## Setup

```bash
pip install -e ".[skeleton,dev]"   # A / C
pip install -e ".[rgb]"            # B
pip install -e ".[demo]"           # live demo
pip install -e ".[preprocess]"     # MediaPipe extraction (mediapipe==1.3.0, same as demo)
pip install -e ".[web]"            # browser demo (web/)
cp .env.example .env               # set TSL_DATA_ROOT
```

Extract keypoints once (resumable; writes `keypoints/mediapipe/<video_id>.npy` + `manifest.json`):

```bash
python -m preprocess.extract_mediapipe --src /path/to/raw --workers 8
```

Python >= 3.10. Train on free Colab or Kaggle with the launchers in `notebooks/`. Pick whichever you like.

## Web demo

A browser page that runs pipelines A / B / C live from the webcam. It shows top-1 / top-5, a history of recognised words, and MediaPipe time and model time per model, separately.

```bash
pip install -e ".[web]"
uvicorn web.app:app --reload       # open http://localhost:8000, press Start
```

Switch models with the dropdown or keys `1` / `2` / `3` (= A / B / C), without restarting the server.
The first run downloads the MediaPipe model file to `~/.cache/tsl/` (shared with extraction).

**Models** are registered in [web/models.json](web/models.json). All three are `mock` until the pipelines have checkpoints.
- `input`: `keypoints` (A, C) or `rgb` (B, upper-body crop).
- `config`: the pipeline YAML; `frames`, `joints` (A, C) and `size` (B) are read from it.
- `backend`: a class from `BACKENDS` in [web/predictor.py](web/predictor.py), `mock` or `torch` (`TorchPredictor` is still a template). Other fields such as `checkpoint` go to its constructor.
- Class order = `tsl.data.classes()` (sorted by gloss ID), the same as training and logits.

**How a clip is built:** the server keeps the last 2.5 s of webcam frames and runs MediaPipe Holistic on each frame once. Each model then gets `frames` samples spread evenly over that window:
- keypoints: `(T, J, 4)`: `tsl.keypoints.prepare()` on every frame of the window, then resampled to `T`;
- rgb: `(T, size, size, 3)` upper-body crops.

**Same extractor as training:** the web demo uses [src/tsl/mediapipe_holistic.py](src/tsl/mediapipe_holistic.py) and `prepare()` from [src/tsl/keypoints.py](src/tsl/keypoints.py). [web/keypoints.py](web/keypoints.py) only wraps them for a live stream and holds the upper-body crop, which `preprocess/crop_upper_body.py` should import.

Frames stay on the machine running the server: the browser sends JPEGs over the WebSocket `/ws/predict` and nothing is saved.

## Data (never in git)

`tsl_one_s_dataset.json` (labels + official split) is in the repo. Everything else lives under `TSL_DATA_ROOT`:

```
raw/                  original MP4s (private Google Drive only)
keypoints/mediapipe/  <video_id>.npy with per-point confidence
crops/                upper-body frames, 256 px short side
checkpoints/<run>/    last.pt (auto-resume), best.pt (chosen on val)
logits/               <pipeline>_<owner>_seed<n>_{val,test}_logits.npy
```

- Raw videos: team-only Google Drive. Never public GitHub, public links, or public Kaggle.
- Kaggle: a **private** dataset with caches only.
- Signers' faces are visible: no frames in public slides without checking the owner's terms.

## Rules

- Official split: 3,327 train / 468 val / 357 test. It is signer-disjoint **per sign** only: within a gloss,
  val/test signers never appear in train, but signers (filename prefix 01-29) overlap across glosses.
  Do not call results "unseen signers" without this caveat.
- Fixed orders (`src/tsl/data.py`): class index sorted by gloss ID, clips sorted by `video_id`. Logits follow them.
- Tune on validation only. Run test once per final model.
- Report top-1, top-5, ms/clip (batch 1, after warm-up, hardware noted), params.

## Workflow

Short branches, PR to `main`. Changes to `src/tsl/` need one review from someone else (see `CODEOWNERS`).
You can merge changes to your own pipeline folder yourself.
