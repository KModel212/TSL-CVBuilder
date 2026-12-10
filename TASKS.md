# Team tasks

**Live checklist (easier to use): [TSL-CVBuilder Team Task Checklist](https://claude.ai/artifact/FLbrWFbph8xKcNnnzoHSCh)**

Use the live checklist or this file, whichever you like. Both are kept in sync.
The live checklist also shows the file and notes for each task.

✅ Done · 🔄 In progress · ⛔ Blocked · ⬜ To do · ❌ Cancelled

## Setup

| | Task | Owner | Day |
|---|---|---|---|
| ✅ | Team proposal and repo structure | Everyone | 1 |
| ✅ | Fill in Member 2's name | Everyone | 1 |
| ✅ | Record the data terms we agreed to | Everyone | 1 |
| ✅ | Set up the shared private Drive | Unassigned | 1 |
| ❌ | Decide GPU for B (or switch B to light D) | KModel212 | 2 |
| ✅ | Pick the demo laptop | Denchanon | 1 |

## Shared preprocessing and scoring

| | Task | Owner | Day |
|---|---|---|---|
| ✅ | Data check | KModel212 | 1 |
| ✅ | List the 4 + 4 mismatched clip IDs | KModel212 | 1 |
| ⬜ | Resolve the mismatched clips with the data owner | KModel212 | 2 |
| ✅ | Official split loader | KModel212 | 1 |
| ✅ | Create and share the evaluation manifest | KModel212 | 1 |
| ✅ | MediaPipe extraction code | NoHaxJustTuL | 1 |
| ✅ | Shared keypoint preparation | NoHaxJustTuL | 1 |
| ✅ | Run MediaPipe on the 4,148 labelled clips | NoHaxJustTuL | 2 |
| ❌ | Upper-body crops | KModel212 | 2 |
| ⬜ | Rest-pose trimming (optional) | Unassigned | 2 |
| 🔄 | Private Kaggle dataset (caches only) | NoHaxJustTuL | 2 |
| ✅ | Scoring: top-1 / top-5 | KModel212 | 1 |
| ✅ | Scoring: ms per clip | KModel212 | 1 |
| ✅ | Save val/test logits | KModel212 | 1 |
| ✅ | Log runs to results/runs.csv | KModel212 | 1 |
| ✅ | Shared training loop with resume | NoHaxJustTuL | 1 |
| ✅ | Shared config (YAML, crops/checkpoints/logits paths) | NoHaxJustTuL | 1 |
| ⬜ | Whole-body keypoints (optional) | Unassigned | 3 |

## Pipeline A: ST-GCN (NoHaxJustTuL)

| | Task | Day |
|---|---|---|
| ✅ | Keypoint dataset | 1 |
| ✅ | ST-GCN model | 1 |
| ✅ | First joint-stream run | 2 |
| ✅ | Bone and motion streams | 3 |
| ⬜ | Hand-only stream (optional) | 3 |
| ⬜ | Rerun on whole-body keypoints (optional) | 4 |
| ✅ | Stream weights on validation | 5 |
| ✅ | Freeze, test once, save logits (3 seeds) | 5 |
| ✅ | Write findings | 6 |

## Pipeline B: RGB video (KModel212), cancelled

| | Task | Day |
|---|---|---|
| ✅ | Backbone and data loader | 1 |
| ✅ | First fine-tuning run | 2 |
| ❌ | Augmentation, MixUp / CutMix | 3 |
| ❌ | Sign-pretrained weights, e.g. WLASL (optional) | 3 |
| ❌ | Multi-view test averaging | 5 |
| ❌ | Freeze, test once, save logits (3 seeds) | 5 |
| ❌ | Write findings | 6 |

Cancelled 2026-12-09 because RGB accuracy was too low. The R3D-18 baseline (seed 0, Colab T4) reached 64.96% val top-1 and 89.74% top-5. No test inference was run. Experiments are recorded in pipelines/b_rgb/README.md.

## Pipeline C: real-time keypoints (Denchanon)

| | Task | Day |
|---|---|---|
| ✅ | Dataset with normalization and motion | 1 |
| ✅ | First 1D-CNN / GRU run | 2 |
| ✅ | Tune speed vs accuracy on CPU | 3 |
| ✅ | Export to ONNX and re-measure | 4 |
| ✅ | Freeze, test once, save logits (3 seeds) | 5 |
| ✅ | Write findings | 6 |

Sweep chose frames=48 (cnn1d, 240k params): 81.8% val top-1, mean of 3 seeds, against 80.6% for the old 32 frames; every config runs under 1.3 ms/clip in ONNX. Details in pipelines/c_light/README.md. Default model c_light_v2 (best.onnx, 0.23 ms/clip in ONNX Runtime, dev timing) runs in the web demo. Final (c_light_v2, seeds 0-2, logged in results/runs.csv): test top-1 83.47% ± 0.69, top-5 95.99% ± 0.35, val top-1 81.84% ± 1.05; model 0.40 ms/clip (ONNX, batch 1) and MediaPipe 2,535 ms/clip (43.6 ms/frame), both on a MacBook Air M3 8 GB. Seed 0's test inference ran twice (accidental identical rerun, disclosed in its report). Findings: pipelines/c_light/FINDINGS.md.

## Demo

| | Task | Owner | Day |
|---|---|---|---|
| ✅ | Browser demo (mock models) | Denchanon | 1 |
| 🔄 | Load real checkpoints in web demo | Denchanon (C) | 6 |
| ✅ | Measure real rest-pose positions (optional) | Denchanon | 3 |
| ✅ | Rest-pose segmenter | Denchanon | 4 |
| ⬜ | Webcam demo app | Denchanon | 4 |
| ⬜ | Measure delay, test with new people | Denchanon | 6 |

Rest pose and segmenter are in the web demo, [web/activity.py](web/activity.py): wrist heights measured on 400 train clips (mid-sign median at shoulder level, rest 0.46-0.67 shoulder widths lower); a sign starts after 3 hands-up frames and ends after 0.6 s without one. demo/segmenter.py (native app) is still a scaffold.

## Final stage

| | Task | Owner | Day |
|---|---|---|---|
| ⬜ | Fuse A + C | NoHaxJustTuL | 6 |
| ✅ | Teacher probabilities (Pipeline A) | NoHaxJustTuL | 6 |
| ✅ | Distilled student (C) | NoHaxJustTuL | 6 |
| ✅ | Publish final weights (A, CKD) | NoHaxJustTuL | 6 |
| ✅ | Results table and findings | Everyone | 6 |
| ✅ | Pipeline C error analysis (val) | NoHaxJustTuL | 6 |
