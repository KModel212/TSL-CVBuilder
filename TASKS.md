# Team tasks

**Live checklist (easier to use): [TSL-CVBuilder Team Task Checklist](https://claude.ai/artifact/FLbrWFbph8xKcNnnzoHSCh)**

Use the live checklist or this file, whichever you like. Both are kept in sync.
The live checklist also shows the file and notes for each task.

✅ Done · 🔄 In progress · ⛔ Blocked · ⬜ To do

## Setup

| | Task | Owner | Day |
|---|---|---|---|
| ✅ | Team proposal and repo structure | Everyone | 1 |
| ⬜ | Fill in Member 2's name | Everyone | 1 |
| ⬜ | Record the data terms we agreed to | Everyone | 1 |
| ⬜ | Decide GPU for B (or switch B to light D) | Member 2 | 2 |
| ⬜ | Pick the demo laptop | Denchanon | 1 |

## Shared preprocessing and scoring

| | Task | Owner | Day |
|---|---|---|---|
| ✅ | Data check | NoHaxJustTuL | 1 |
| ⬜ | List the 4 + 4 mismatched clip IDs | NoHaxJustTuL | 1 |
| ✅ | Official split loader | NoHaxJustTuL | 1 |
| ✅ | MediaPipe extraction code | Denchanon | 1 |
| ✅ | Shared keypoint preparation | Denchanon | 1 |
| ⬜ | Run MediaPipe on all 4,152 clips | Denchanon | 2 |
| ⬜ | Upper-body crops | Member 2 | 2 |
| ⬜ | Rest-pose trimming (optional) | Unassigned | 2 |
| ⬜ | Private Kaggle dataset (caches only) | Unassigned | 2 |
| ⬜ | Scoring: top-1 / top-5 | Denchanon | 1 |
| ⬜ | Scoring: ms per clip | Denchanon | 1 |
| ⬜ | Save val/test logits | Denchanon | 1 |
| ⬜ | Log runs to results/runs.csv | Denchanon | 1 |
| ⬜ | Shared training loop with resume | Unassigned | 1 |
| ⬜ | Whole-body keypoints (optional) | Unassigned | 3 |

## Pipeline A: ST-GCN (NoHaxJustTuL)

| | Task | Day |
|---|---|---|
| ⬜ | Keypoint dataset | 1 |
| ⬜ | ST-GCN model | 1 |
| ⬜ | First joint-stream run | 2 |
| ⬜ | Bone and motion streams | 3 |
| ⬜ | Stream weights on validation | 5 |
| ⬜ | Freeze, test once, save logits | 5 |
| ⬜ | Write findings | 6 |

## Pipeline B: RGB video (Member 2)

| | Task | Day |
|---|---|---|
| ⬜ | Backbone and data loader | 1 |
| ⬜ | First fine-tuning run | 2 |
| ⬜ | Augmentation, MixUp / CutMix | 3 |
| ⬜ | Multi-view test averaging | 5 |
| ⬜ | Freeze, test once, save logits | 5 |
| ⬜ | Write findings | 6 |

## Pipeline C: real-time keypoints (Denchanon)

| | Task | Day |
|---|---|---|
| ⬜ | Dataset with normalization and motion | 1 |
| ⬜ | First 1D-CNN / GRU run | 2 |
| ⬜ | Tune speed vs accuracy on CPU | 3 |
| ⬜ | Export to ONNX and re-measure | 4 |
| ⬜ | Freeze, test once, save logits | 5 |
| ⬜ | Write findings | 6 |

## Demo

| | Task | Owner | Day |
|---|---|---|---|
| ✅ | Browser demo (mock models) | NoHaxJustTuL | 1 |
| ⬜ | Load real checkpoints in web demo | Unassigned | 6 |
| ⬜ | Rest-pose segmenter | Denchanon | 4 |
| ⬜ | Webcam demo app | Denchanon | 4 |
| ⬜ | Measure delay, test with new people | Denchanon | 6 |

## Final stage

| | Task | Owner | Day |
|---|---|---|---|
| ⬜ | Fuse A + B | NoHaxJustTuL | 6 |
| ⬜ | Teacher probabilities | Member 2 | 6 |
| ⬜ | Distilled student (C) | Denchanon | 6 |
| ⬜ | Results table and findings | Everyone | 6 |
