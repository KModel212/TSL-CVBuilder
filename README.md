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
cp .env.example .env               # set TSL_DATA_ROOT
```

Extract keypoints once (resumable; writes `keypoints/mediapipe/<video_id>.npy` + `manifest.json`):

```bash
python -m preprocess.extract_mediapipe --src /path/to/raw --workers 8
```

Python >= 3.10. Train on free Colab or Kaggle with the launchers in `notebooks/`. Pick whichever you like.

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
