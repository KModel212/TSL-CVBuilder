# Thai Sign Language Recognition from Raw Video: Final Report

*Data: TSL-ONE-S raw videos with labels, shared with us by the dataset owner. Final report, 9 Dec 2026 (three people, three days, 7–9 Dec 2026). It replaces the team proposal of 7 Dec 2026, which is kept in the Git history of this file. Section numbers are unchanged.*

## 1. Overview and goal

**Goal.** Beat the published results for Thai isolated (single-word) sign recognition on TSL-ONE-S, then ship one small model that recognizes single words live from a webcam.

- **Data:** 184 signs, 29 signers from 9 deaf schools, 4,152 clips filmed in the wild. We have the raw MP4 videos and their labels.

- **Published results:** SPOTER on keypoints **80.8% top-1**; I3D on RGB video **79.7% top-1**.

- **Inspiration:** CVPR 2026 MSLR / SignEval 2026. Track 1 winners used multi-stream skeleton graph networks; the Track 2 (isolated) winner used a CNN ensemble with CutMix/MixUp.

**Result.** Both keypoint models beat the published results on the official split (test top-1, mean ± SD over 3 seeds):

| Model | Test top-1 | Model time per clip | Params |
|---|---|---|---|
| A: 4-stream ST-GCN | **88.14 ± 0.74** | 17.0 ms (Apple M5, MPS) | 8,441,312 |
| CKD: C distilled from A | **85.43 ± 0.91** | 0.43 ms (Apple M5 CPU, ONNX) | 240,376 |
| C: light 1D-CNN | **83.47 ± 0.69** | 0.40 ms (MacBook Air M3 CPU, ONNX) | 240,376 |

The official split is signer-disjoint **per sign**: signer prefixes overlap across glosses, so these are not globally unseen-signer results.

**What happened to the plan.** We shared one preprocessing step (MediaPipe keypoints) and one split and scoring. A (skeleton) and C (real-time keypoints) were built and tested. B (RGB video) was cancelled on 9 Dec because its validation accuracy (65%) was far below the keypoint models. The final stage therefore distilled A, not an A + B ensemble, into C. Fusing A + C has not started.

**Timeline as it ran**

| Date | Shared | A (NoHaxJustTuL) | B (KModel212) | C (Denchanon) |
|---|---|---|---|---|
| 7 Dec | Data check, official split, MediaPipe extraction of all clips, scoring and results log | Extraction and keypoint preparation (shared jobs) | Backbone and data loader | Model, training, ONNX export, browser demo |
| 8 Dec | Evaluation manifest committed | ST-GCN, 4 streams × 3 seeds, ensemble weights, test once, findings | R3D-18 fine-tuning run | Speed vs accuracy sweep, test once, findings, rest-pose segmenter |
| 9 Dec | Weights published (`models/`) | Distillation of A into C (CKD), test once | Results recorded; cancelled | Skeleton overlay; web demo offers C or CKD, opens on CKD |

## 2. Data handling rules

Terms we agreed to:

- Use the videos for **non-commercial research** only, under the owner's terms.
- Raw videos stay on the team's **private** Google Drive. Never public GitHub, public links or a public Kaggle dataset.
- Kaggle holds only a **private** dataset of caches (keypoints and the manifest), never raw videos.
- Signers' faces are visible: **no frames** in public slides or reports without checking the owner's terms.
- Trained weights that contain no videos or frames may be published. The final A and CKD weights are in `models/`.

## 3. Shared setup

### 3.1 Check the data

| Check | Answer |
|----|----|
| Number of videos found (expect 4,152) | **4,152 MP4 files**, matching the expected count. But 4 JSON entries have no file (`01_08_0266`, `15_08_0267`, `16_01_0020`, `16_01_0028`, all train) and 4 files have no JSON entry (`11_04_0134`, `25_01_0028`, `25_08_0277`, `25_08_0278`). Not yet resolved with the owner. |
| Label format and number of classes (expect 184) | **JSON**, in `tsl_one_s_dataset.json`: each gloss contains video instances with video_id, split and region. **184 classes**. |
| Is the signer ID available for every video? | Every filename has a prefix 01–29 that appears to identify the signer. There is no explicit signer_id field. |
| Did the owner send the official train/val/test split? | Yes: the JSON holds **3,327 train / 468 validation / 357 test**, confirmed on 7 Dec. |
| Resolution, fps, duration range | Widths 242–1,152 px, heights 366–1,080 px. 24–30.008 fps, mostly 29.97. 0.534–6.473 s. |
| Corrupt or unreadable files | **None**: all 4,152 videos decode fully with FFmpeg. |
| Do clips start and end in the hands-on-lap rest pose? | **Not consistently.** Some start or end with hands raised. |

### 3.2 The split

All pipelines use the official split, frozen in **`data/manifests/evaluation-confirmed.json`** (3,327 / 468 / 357, committed to Git, SHA-256 `5feed9c1…`). It fixes split membership, class indices and clip order. The official guarantee is signer-disjointness per sign: within a gloss, validation and test signers are not in that gloss's training set, but signer prefixes overlap across glosses.

### 3.3 Preprocessing, done once and shared

1. **Keypoints (done).** MediaPipe Holistic on all 4,148 labelled clips that have a video, on an Apple M5 in about 25 minutes. One `(T, 553, 4)` `.npy` per clip with per-point confidence, about 2.0 GB, shared privately. 0 failures. Mean detection rate: pose 1.00, left hand 0.91, right hand 0.91, face 0.97. Training, extraction and the web demo share `src/tsl/mediapipe_holistic.py` and `tsl.keypoints.prepare()`, which picks the 68 upper-body joints (`upper68`: shoulders, elbows, wrists, both hands, 20 face points), fills short gaps and normalizes by the shoulders.
2. **Upper-body crops: cancelled** with Pipeline B, their only user.
3. **Rest-pose trimming and whole-body keypoints (RTMW): not done.** Both were optional.
4. Training never decodes MP4s: every keypoint model reads the cache.

### 3.4 Scoring rules (everyone followed these)

Implemented in `src/tsl/` and described in `docs/scoring.md`.

1. **Top-1** on the official test set (main number) and **top-5**.
2. **Speed per clip:** batch size 1 after warm-up, averaged over 100 clips, hardware noted. Keypoint extraction is timed separately.
3. **Model size** (parameters) and **input type**.
4. **No tuning on the test set.** Everything is chosen on validation, and test inference runs once per final model and seed. One extra run (C, seed 0, an identical accidental rerun) is disclosed.
5. **3 seeds** (0, 1, 2) for every final model; mean ± SD reported. One test clip is about 0.28%.
6. Validation and test logits are saved as `<pipeline>_<owner>_seed<n>_{val,test}_logits.npy`. Every kept run is logged automatically in `results/runs.csv`, and a test result is locked to its validation report.

### 3.5 Compute used

- A: 10 of 12 stream runs on a Kaggle T4 (about 31 min each), 2 on an Apple M5 MacBook (16 GB). Scored on the M5 (MPS).
- B: one run on a Colab T4.
- C: trained and scored on the CPU of a MacBook Air M3 (8 GB), 2–4 min per run.
- CKD: trained and scored on the M5 CPU, about 3.5 min per run.

## 4. Pipeline A: Multi-stream skeleton graph model (ST-GCN)

**Why:** the design that won CVPR 2026 Track 1, fed with our own MediaPipe keypoints. It became the best model.

### Steps

1. Trained on the shared MediaPipe keypoints (`upper68`, 32 frames) with the official split and validation-based checkpointing.
2. Built four streams: joint, bone (joint minus parent), joint motion, bone motion. Each trained with seeds 0, 1 and 2 (12 runs).
3. Per seed, averaged the streams' softmax scores with weights grid-searched (step 0.1) on validation.
4. Ran test once per seed. Whole-body keypoints and a hand-only stream were not tried.

### Final settings

The proposal's starting values were used unchanged (`configs/a_stgcn.yaml`); there was no hyperparameter search.

| Setting | Value |
|----|----|
| Joints | 68 (`upper68`) |
| Network | 6 ST-GCN blocks, 64-64-128-128-256-256, temporal kernel 9, learnable adjacency; about 2.1M parameters per stream |
| Frames | 32 |
| Optimizer | AdamW, lr 1e-3, weight decay 0.05, one-cycle, 80 epochs, batch 64 |
| Regularization | dropout 0.3, label smoothing 0.1, MixUp (alpha 0.2) on 50% of batches |
| Augmentation | rotation ±15°, scale 0.85–1.15, shear 0.15, temporal crop 80–100%, hand dropout 0.1, no flips |

### Pitfalls

- Low-confidence points are zeroed by `prepare()` rather than fed as noise.
- MediaPipe's "left hand" is the signer's left. No clip is flipped without swapping hands.
- Accuracy stops improving after about epoch 50; 50 epochs would save about 35% of compute.

## 5. Pipeline B: RGB video model (cancelled)

**Why it was planned:** pixels carry handshape and facial detail that keypoints lose, and RGB models make different mistakes, which should help fusion.

**What was built.** A torchvision **R3D-18** pretrained on Kinetics-400 (VideoMAE was not implemented), on full frames, 16 frames at 112 px. Trained for 25 epochs on a Colab T4, seed 0, batch 4 with gradient accumulation 4.

**Result.** Best validation top-1 **64.96%** (top-5 89.74%) at epoch 23. No test inference was run.

**Decision.** Cancelled on 9 Dec 2026: the gap to the keypoint models (17–23 points on validation, against C and A) was too large to close in the time left. Crops, MixUp/CutMix, sign-pretrained weights and multi-view testing were dropped. The code and experiments stay in `pipelines/b_rgb/` as a record.

## 6. Pipeline C: Light real-time keypoint model

**Why:** the live demo runs MediaPipe on a laptop webcam, so the deployed model must take MediaPipe keypoints and be fast. It is also the student in distillation.

### Steps

1. Same MediaPipe keypoints and `prepare()` as the demo (`upper68`).
2. Per frame: x and y, their frame-to-frame motion, and a "hand seen" flag per hand: 274 features. Points below confidence 0.5 are zeroed.
3. Compared a 1D-CNN (embedding, depthwise temporal conv blocks with residuals, mean + max pooling) with a GRU.
4. Swept one setting at a time on validation, then reran the best configs with seeds 1 and 2.
5. Exported to ONNX and measured on the laptop CPU. The final model is `c_light_v2`.

### Final settings

| Setting | Value |
|----|----|
| Model | 1D-CNN: embedding 192, 3 blocks, kernel 5, dropout 0.3; 240,376 parameters |
| Frames | 48 (32 was the starting value) |
| Optimizer | AdamW, lr 1e-3, weight decay 0.05, cosine schedule, 80 epochs, batch 64, label smoothing 0.1 |
| Augmentation | rotation ±15°, scale 0.85–1.15, shear ±0.15, temporal crop 80–100%, hand drop 0.1, no flips |
| Speed | 0.40 ms per clip in ONNX Runtime (target was under 10 ms); MediaPipe 2,535 ms per clip on the same laptop |

### Pitfalls

- The deployed model is trained on MediaPipe keypoints, with the same extractor and settings as the demo.
- MediaPipe, not the model, limits the live demo (about 23 frames per second on one process).

## 7. Owners (3 people)

| Person | Main pipeline | Shared jobs done | Final-stage job | Status |
|----|----|----|----|----|
| Member 1: NoHaxJustTuL | A: multi-stream ST-GCN | MediaPipe extraction, split loader, keypoint preparation, training loop and config, evaluation manifest | Teacher probabilities and distilled student (CKD); A + C fusion | A done; CKD done; fusion not started |
| Member 2: KModel212 | B: RGB video model | Data check, scoring, logits and results log | – | B cancelled 9 Dec |
| Member 3: Denchanon | C: light real-time keypoint model | Browser demo, rest-pose segmenter | Live webcam demo | C done; demo in progress |

## 7b. Final stage: fusion, distillation and real-time demo

### Fusion (best accuracy)

Planned as A + B. With B cancelled it becomes A + C, with weights chosen on validation (`fusion/fuse.py`). **Not started.**

### Distillation (best speed): done

1. **Teacher:** each seed's frozen A ensemble on the training clips, the three seeds' probabilities averaged and softened at T = 1, 2 and 4 (`fusion/distill_teacher.py`).
2. **Student:** `c_light_v2` unchanged, trained with loss `alpha · T² · KL + (1 − alpha) · CE` (`fusion/distill.py`), scored as pipeline `CKD`.
3. **Choice on validation:** 5 configs × 3 seeds. alpha 0.9 / T 2 scored 83.26, alpha 0.7 / T 2 83.12 and alpha 0.7 / T 1 81.05. Configs within 1 point tie, so the proposal's alpha 0.7 / T 2 was kept. It passed the gate of beating C by at least 1 val point (+1.28), so test ran once per seed.
4. **Result:** test top-1 **85.43 ± 0.91** against C's 83.47 ± 0.69, top-5 97.76 ± 0.23 against 95.99 ± 0.35, at the same size and speed.
5. **Caveat:** the teacher is in-sample. A gets 99.97% top-1 on its own training clips, so its soft targets are overconfident. An out-of-fold teacher (5 folds × 4 streams, about 10 h on a Kaggle T4) is the fallback if this is questioned.

### Real-time demo

1. The browser demo (`web/`) runs MediaPipe Holistic on the webcam stream on the local server and keeps the last 2.5 s of frames. The browser sends frames to that server; none are saved.
2. **Rest pose,** measured on 400 train clips: mid-sign, the highest wrist is at shoulder level (median); at rest it is 0.46–0.67 shoulder widths lower.
3. **Segment:** a sign starts when a wrist rises above half a shoulder width below the shoulders for 3 frames, and ends after 0.6 s with no raised hand. One prediction covers the whole sign.
4. The page offers C and CKD (seed 0 of `models/ckd/`) in a Model dropdown and opens on CKD. It shows top-1 and top-5.
5. **Not done yet:** the native Python webcam app, measuring the delay from sign end to word (target under 300 ms), and testing with people not in the dataset.

## 8. Shared results log

Final models, mean ± SD over seeds 0, 1 and 2. Per-seed rows, hardware and notes are in `results/runs.csv`.

| Date | Who | Pipeline | Input | What | Seeds | Val top-1 | Test top-1 | Test top-5 | ms / clip (hardware) | Params | Notes |
|----|----|----|----|----|----|----|----|----|----|----|----|
| (paper) | – | SPOTER | kp | published | – | – | 80.8 | – | – | – | target |
| (paper) | – | I3D | RGB | published | – | – | 79.7 | – | – | – | target |
| 8 Dec | NoHaxJustTuL | A | kp | 4-stream ST-GCN, upper68, val-chosen weights | 0–2 | 87.82 ± 0.46 | **88.14 ± 0.74** | 96.45 ± 0.48 | 17.0 (Apple M5, MPS) | 8,441,312 | MediaPipe 629 ms/clip on M5 |
| 8 Dec | Denchanon | C | kp | c_light_v2: 1D-CNN, 48 frames, upper68 | 0–2 | 81.84 ± 1.05 | 83.47 ± 0.69 | 95.99 ± 0.35 | 0.40 (MacBook Air M3 CPU, ONNX) | 240,376 | MediaPipe 2,535 ms/clip on M3; seed 0 test ran twice (disclosed) |
| 9 Dec | NoHaxJustTuL | CKD | kp | c_light_v2 distilled from A, alpha 0.7, T 2 | 0–2 | 83.12 ± 0.30 | 85.43 ± 0.91 | 97.76 ± 0.23 | 0.43 (Apple M5 CPU, ONNX) | 240,376 | In-sample teacher |
| 9 Dec | KModel212 | B | RGB | R3D-18, Kinetics-400, 16 × 112 px | 0 | 64.96 | – | – | – | – | Val only; cancelled |

## 9. Member findings

Full write-ups: `pipelines/a_stgcn/FINDINGS.md`, `pipelines/c_light/FINDINGS.md`, `pipelines/b_rgb/README.md` and `fusion/README.md`.

### 9.1 Pipeline A: ST-GCN (owner: NoHaxJustTuL)

**What I tried:** the proposal's starting values unchanged: four streams × three seeds on `upper68` keypoints, ensembled per seed with weights chosen on validation.

**What worked:**

- The ensemble adds 1.7–2.1 val points over the best single stream in every seed.
- Joint and bone motion are the strongest streams. Joint motion is weakest alone but still gets 0.2–0.3 weight.
- Seeds agree within 1.7 points per stream, and test (88.14) is slightly above validation (87.82), so choosing weights on validation did not overfit.

**What did not:**

- The ensemble weights change by seed (each seed drops a different stream), so the exact weights mean little.
- Training plateaus after about epoch 50.
- 4 training clips have no video and were skipped.

**Hardest signs:** 47 of 184 classes have at least one test error. The same similar pairs are confused on validation and test: Aunt ↔ Uncle, Grandmother ↔ Grandma, the fingerspelled vowels u ↔ ee, Chicken egg ↔ Duck egg, Great-grandmother ↔ Great-grandfather. Most differ in finger detail or a small part of the motion.

**Next steps:** whole-body keypoints, a hand-only stream or more frames, aimed at the finger-detail confusions.

| Stream | Val top-1, mean of 3 seeds |
|---|---|
| joint | 85.83 |
| bone motion | 85.47 |
| bone | 84.04 |
| joint motion | 80.99 |
| 4-stream ensemble | 87.82 |

### 9.2 Pipeline B: RGB video model (owner: KModel212)

The R3D-18 baseline (Kinetics-400, full frame, 16 frames at 112 px, Colab T4, seed 0) reached **64.96% val top-1** and 89.74% top-5 after 25 epochs. That is 17–23 points below the keypoint models (C 81.84, A 87.82), so Pipeline B was cancelled on 9 Dec 2026 and never run on test. Details are in `pipelines/b_rgb/README.md`.

| Backbone / pretraining | Frames x size | Val top-1 | GPU / time | Notes |
|---|---|---|---|---|
| R3D-18 / Kinetics-400 | 16 × 112 | 64.96 | Colab T4, 25 epochs | best epoch 23; cancelled |

### 9.3 Pipeline C: real-time keypoint model (owner: Denchanon)

**What I tried:** a one-at-a-time sweep from the starting values (embedding, blocks, kernel, frames, joint set, GRU size) on validation, then reruns of the best configs with 3 seeds.

**What worked:**

- 48 frames instead of 32: +1.2 val points over 3 seeds, same size. This became the default.
- 1D-CNN over GRU: 81.41 against 79.06 val, with less than half the parameters.
- Face points: `upper68` beat the 75-point pose + hands set by 1.5 points.
- Writing the depthwise conv as a sum of shifted copies: the same maths, 10–100× faster than `Conv1d` on macOS arm, and it exports cleanly to ONNX.

**What did not:** smaller models (embedding 96 lost 4.5 points to save about 0.1 ms), a small GRU (74.79), and combining the two best changes. One seed is not enough: the same config moves 2.3–2.6 points between seeds.

**Speed notes:** every swept config ran in 0.2–1.3 ms per clip in ONNX Runtime, so model size never decided anything. MediaPipe costs about 6,000 times the model.

**Next steps:** measure the live delay and test with new people on the demo laptop.

| Model | Val top-1 | ms / clip | Params | Notes |
|---|---|---|---|---|
| c_light_v2 (1D-CNN, 48 frames) | 81.84 (3 seeds) | 0.40 | 240,376 | Final; test 83.47 ± 0.69 |
| 1D-CNN, 32 frames | 80.63 (3 seeds) | 0.3–0.6 | 240,376 | Starting values |
| GRU, hidden 192, 2 layers | 79.06 | 0.9–1.3 | 533,368 | Slower and less accurate |
| 1D-CNN, embedding 96 | 76.92 | 0.2 | 92,632 | Smallest tried |

### 9.4 Final stage (owner: NoHaxJustTuL; demo: Denchanon)

**Fusion members and weights:** A + C fusion not started.

**Distilled student result:** CKD (alpha 0.7, T 2) reaches 85.43 ± 0.91 test top-1, +1.96 over C alone, at the same 240k parameters and under 1 ms per clip. Distillation also narrowed the seed spread on validation (0.64 points against 2.56). T = 1 was worse than no teacher, because the in-sample teacher is nearly a hard label at T = 1.

**Live demo notes:** the browser demo runs CKD by default (C one click away) with the rest-pose segmenter. MediaPipe limits the frame rate. The delay and the test with new people are not measured yet.

## 10. Open questions

**Answered**

1. Official split and signer IDs: the official split was in the JSON and confirmed on 7 Dec. Signer IDs exist only as filename prefixes (3.1, 3.2).
2. GPU for Pipeline B: B trained on a Colab T4, then was cancelled for low accuracy.
3. Demo laptop: the MacBook Air M3 (8 GB), where C was benchmarked.
4. What we may publish: see Section 2. Weights without videos or frames are published in `models/`.

**Still open**

1. Resolve the 4 + 4 mismatched clips with the dataset owner.
2. Fuse A + C on validation.
3. Measure the live delay and test with people not in the dataset.

## References

- TSL-ONE-S: [tsl-one.github.io](https://tsl-one.github.io); IEEE Access 2026 (IEEE Xplore doc 11421897).

- CVPR 2026 MSLR workshop, "SignEval 2026 Challenge Results".

- SPOTER: Bohacek and Hruz, WACV Workshops 2022. I3D: Carreira and Zisserman, CVPR 2017.

- ST-GCN: Yan et al., AAAI 2018. SAM-SLR (RGB + skeleton fusion for isolated sign recognition): Jiang et al., CVPR Workshops 2021.

- R3D-18: Tran et al., "A Closer Look at Spatiotemporal Convolutions for Action Recognition", CVPR 2018.

- Knowledge distillation: Hinton, Vinyals and Dean, "Distilling the Knowledge in a Neural Network", 2015.

- MediaPipe Holistic: Google MediaPipe project.
