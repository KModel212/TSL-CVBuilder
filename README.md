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
cp .env.example .env               # set TSL_DATA_ROOT
```

Python >= 3.10. Train on free Colab or Kaggle with the launchers in `notebooks/`. Pick whichever you like.

## Web demo

A browser page that runs a model live from the webcam. It shows top-1 / top-5, a history of recognised words, and latency per model.

```bash
pip install -r requirements.txt
uvicorn web.app:app --reload       # open http://localhost:8000, press Start
```

Switch models with the dropdown or keys `1` / `2` / `3`, without restarting the server.

Models are registered in [web/models.json](web/models.json). The first entry is the default, and each model loads on first use.
- `backend` picks a class from `BACKENDS` in [web/predictor.py](web/predictor.py): `mock` for now, or `torch`. `TorchPredictor` is still a template.
- Every other field (`checkpoint`, `clip_len`, ...) goes to that class's constructor.
- Class order = gloss order in `tsl_one_s_dataset.json`.

Frames stay on the machine running the server: the browser sends 224×224 JPEGs over the WebSocket `/ws/predict` and nothing is saved.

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

- Official signer-independent split: 3,327 train / 468 val / 357 test.
- Tune on validation only. Run test once per final model.
- Report top-1, top-5, ms/clip (batch 1, after warm-up, hardware noted), params.

## Workflow

Short branches, PR to `main`. Changes to `src/tsl/` need one review from someone else (see `CODEOWNERS`).
You can merge changes to your own pipeline folder yourself.
