# Pipeline C findings: real-time keypoint model

Owner: Denchanon (Member 3). For proposal Section 9.3.

**Result.** The final model, `c_light_v2`, gets **83.47% ± 0.69 test top-1** (95.99% ± 0.35 top-5), as mean ± SD over seeds 0, 1 and 2. It is a 240k-parameter 1D-CNN on MediaPipe keypoints. The model itself takes **0.40 ms per clip** on a laptop CPU, but MediaPipe extraction takes 2,535 ms per clip. So for the live demo, MediaPipe is the cost that matters, not the model.

All numbers use the shared manifest (`manifest_sha256` `5feed9c1…`) and are logged in `results/runs.csv`. The official split is signer-disjoint per sign; signer prefixes overlap across glosses, so these are not results on globally unseen signers. Keep that in mind when comparing with the published targets (SPOTER 80.8%, I3D 79.7% top-1).

## What I tried

- **Input.** The shared MediaPipe Holistic cache, prepared with `tsl.keypoints.prepare()`: aspect correction, short gaps filled, centred on the shoulders and scaled by shoulder width.
  - Joint set `upper68`: shoulders, elbows, wrists, both hands and 20 face points.
  - Per frame: x and y, their frame-to-frame motion, and one "hand seen" flag per hand. That is 274 numbers, after points below confidence 0.5 are zeroed.
  - The web demo runs the same preparation and feature code.
- **Augmentation (train only).** Rotation ±15°, scale 0.85–1.15, shear ±0.15, a random 80–100% time window, and dropping one hand 10% of the time. No horizontal flip.
- **Models.**
  - `cnn1d`: embedding, then depthwise temporal conv blocks with residuals, then mean+max pooling.
  - `gru`: embedding, then a one-direction GRU.
- **Training.** AdamW (lr 1e-3, weight decay 0.05), cosine schedule, label smoothing 0.1, 80 epochs, batch 64. The best epoch is chosen on validation top-1.
  - Training runs on the CPU of a MacBook Air M3, about 2–4 minutes per run.
- **Sweep.** [sweep.py](sweep.py) changes one setting at a time from the proposal's starting values: embedding, blocks, kernel, frames, joint set and GRU size. It then reruns the best two configs and the baseline with seeds 1 and 2. Everything is tuned on validation only. The full table is in [README.md](README.md#speed-vs-accuracy-val-cpu).

## What worked

- **48 frames instead of 32.** +1.2 points val top-1 over 3 seeds (81.84 vs 80.63), with the same parameter count. This became the default.
- **1D-CNN over GRU.** At the starting values, `cnn1d` beat the 2-layer GRU (81.41 vs 79.06 val) with less than half the parameters, and ran faster on CPU.
- **Face points.** `upper68`, which includes 20 face points, beat the 75-point pose+hands set by 1.5 points (single seed).
- **Depthwise conv as a sum of shifted copies.** It is the same maths as `nn.Conv1d(groups=C)`, but PyTorch on macOS arm ran `Conv1d` 10–100× slower (one training step: 550 ms against 32 ms). It also exports cleanly to ONNX.

## What did not

- **Smaller models.** Embedding 128 lost 2.4 points and embedding 96 lost 4.5, while saving only about 0.1 ms.
- **Small GRU** (hidden 128, one layer): 74.79 val, 6.6 points below the baseline.
- **Combining the two best changes.** 48 frames with kernel 3 scored 80.98 (single seed), below 48 frames alone.
- **Changes within noise.** Kernel 3 (+0.8 over 3 seeds), kernel 7, 2 or 4 blocks, 24 frames and embedding 256 were all within ±0.6 points on one seed. None is a clear gain.
- **One seed is not enough.** The same config moves 2.3–2.6 points between seeds. For example, 48 frames scored 83.12 on seed 0 but averages 81.84. On 468 validation clips, one clip is 0.21 points.

## Speed notes

All on a MacBook Air 13-inch 2024 (M3, 8 GB), CPU only.

| Step | Time | How it was measured |
|---|---|---|
| Model (`c_light_v2`, ONNX Runtime) | 0.40 ms/clip | `benchmark.py`, batch 1, 100 val clips, mean of 3 seeds |
| MediaPipe Holistic extraction | 2,535 ms/clip (43.6 ms/frame) | [time_mediapipe.py](../../preprocess/time_mediapipe.py), same 100 raw clips, one process |

- Every swept config ran in 0.2–1.3 ms per clip in ONNX Runtime, far under the 10 ms target. Model size never decided anything.
- MediaPipe costs about 6,000 times the model. On one process that is about 23 frames per second, so the live demo is limited by MediaPipe.
- Development timings vary up to 2× between runs of the same model, so differences under about 0.3 ms mean nothing.
- The demo laptop is this MacBook Air M3 (8 GB), so these times apply to the demo.

## Results

| Model | Val top-1 | Test top-1 | ms / clip | Params | Notes |
|---|---|---|---|---|---|
| **c_light_v2** (cnn1d, 48 frames) | 81.84 ± 1.05 | **83.47 ± 0.69** | 0.40 | 240,376 | Final. 3 seeds; test top-5 95.99 ± 0.35 |
| cnn1d, 32 frames (starting values) | 80.63 (3 seeds) | – | 0.3–0.6 | 240,376 | Old default |
| cnn1d, kernel 3 | 81.41 (3 seeds) | – | 0.4–0.6 | 239,224 | Tie with the old default |
| gru, hidden 192, 2 layers | 79.06 | – | 0.9–1.3 | 533,368 | Slower and less accurate |
| cnn1d, mp75 joints | 79.91 | – | 0.4 | 245,752 | No face points |
| cnn1d, embedding 96 | 76.92 | – | 0.2 | 92,632 | Smallest tried |

Test is reported only for the final model. Single-seed rows are one seed. Rows other than the final are development timings.

**Disclosure.** Seed 0's test inference ran twice. The second run was an accidental rerun of the same config, caused by a shell quoting mistake. Its logits were bit-identical and were never scored. The seed 0 test report records `test_run_count 2` with this note.

## Next steps

- Measure the delay from a sign to its prediction in the live demo, and test with new people.
- Distillation is done: `c_light_v2` trained as the student of Pipeline A (CKD) reaches 85.43% ± 0.91 test top-1. See [fusion/README.md](../../fusion/README.md).
- Error analysis (validation, 3 retrained seeds): most errors are near-identical sign pairs such as kinship terms, Thai vowels and egg types, not keypoint failures. Distillation mostly made C stable across seeds. See [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).
- Error analysis (test, the 3 final runs' saved logits, post-hoc): the same kind of errors (minimal pairs, underconfidence, not keypoint quality), plus numbers confused with fingerspelled letters. Which classes are hard barely carries over between splits (per-class correlation 0.25). A confidence threshold of 0.5 keeps 65% of test clips at 94.0% accuracy. See [ERROR_ANALYSIS_TEST.md](ERROR_ANALYSIS_TEST.md).
