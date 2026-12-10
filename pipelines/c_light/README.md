# Pipeline C: light real-time keypoint model

Owner: @Denchanon (Member 3). Scoring owner token: `Denchanon`, pipeline `C`.

A small model on MediaPipe keypoints that is fast enough for the live demo (proposal Section 6).
It is also the student in distillation (Section 7b): see [fusion/README.md](../../fusion/README.md) for the distilled `CKD` result.

```bash
pip install -e ".[skeleton,dev,light]"
python -m pipelines.c_light.train --config configs/c_light.yaml                  # train + val logits
python -m pipelines.c_light.train --set model=gru run_name=c_light_gru           # GRU instead
python -m pipelines.c_light.export_onnx --checkpoint $TSL_DATA_ROOT/checkpoints/c_light_v2/best.pt
python -m pipelines.c_light.benchmark  --checkpoint $TSL_DATA_ROOT/checkpoints/c_light_v2/best.pt \
    --hardware "describe the demo laptop"
python -m pipelines.c_light.error_analysis                                       # val error analysis
python -m pipelines.c_light.error_analysis --split test                          # test error analysis (saved logits)
python -m pytest tests/test_c_light.py
```

Then score with the command `train` prints (`python -m tsl.metrics score ...`, add `--benchmark`).
Follow the [shared scoring guide](../../docs/scoring.md). The scorer writes `results/runs.csv`, so do not add rows by hand.
Record findings in proposal Section 9.3; the current text is in [FINDINGS.md](FINDINGS.md). The validation error analysis is in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md), the test one in [ERROR_ANALYSIS_TEST.md](ERROR_ANALYSIS_TEST.md).

## Input

- **Cache:** the shared MediaPipe cache made by `preprocess/extract_mediapipe.py`, in `TSL_DATA_ROOT/keypoints/mediapipe/`. On Colab, set `TSL_KEYPOINTS_DIR` to a local copy.
  - One `(T, 553, 4)` `.npy` per clip.
  - A `manifest.json` with each clip's width and height.
  - Details are in [docs/data_check.md](../../docs/data_check.md).
- **Split order and labels:** from `tsl.data` (`data/manifests/evaluation-confirmed.json` when present). Clips are in `video_id` order.
  - Training works without that manifest.
  - Exporting logits and the benchmark need it. Get it from the data lead; it is not in git.
- **Preparation:** `tsl.keypoints.prepare()` takes the `joints` set (`upper68` by default), fixes the aspect ratio, fills short gaps, and centres and scales on the shoulders. The web demo calls the same function on its buffer, so training and demo input match.

## What the model sees

[features.py](features.py) does the same steps in training and in the demo:

1. Training only: a random 80-100% window of the prepared clip.
2. `tsl.keypoints.resample` to `frames` (48) frames. The demo's `web/app.py` already does this step.
3. Training only ([dataset.py](dataset.py)): rotation ±15°, scale 0.85-1.15, shear ±0.15, drop a hand (10%). `augment.hflip` (default 0) mirrors the clip with the hands swapped, using `tsl.keypoints.hflip`.
4. Per frame:
   - x, y of each joint, after points below `conf_threshold` become zeros
   - their motion (`tsl.keypoints.motion`)
   - one "hand seen" flag per hand

   For upper68 that is 274 numbers.

The feature settings, including `joints`, are saved in each checkpoint and ONNX file. The demo always uses the ones the model was trained with. If the YAML's `joints` differs, it stops with a clear error.

## Models

[model.py](model.py), chosen with `model:` in the config.
- `cnn1d` (default): embedding 192, then 3 blocks of depthwise temporal conv (kernel 5), pointwise layer and residual, then mean+max pooling. 240k parameters.
- `gru`: embedding, then a 2-layer one-direction GRU (hidden 192). 533k parameters.

The depthwise conv is written as a sum of shifted copies, not `nn.Conv1d`. It is the same maths, but PyTorch on macOS arm runs `Conv1d` 10-100× slower (one training step: 550 ms against 32 ms).

## Training rules built in

- `best.pt` is chosen on **validation** top-1 only.
- `last.pt` is saved every epoch. Running the same command again resumes from it.
  - `--stop-after N` ends a session after N epochs (useful on Colab).
  - A changed config with the same `run_name` is refused, so give each config its own `run_name`.
- At the end, the best model's val logits go to `TSL_DATA_ROOT/logits/<run_name>/C_Denchanon_seed<n>_val_logits.npy`, with ID and class sidecars, through `tsl.logits.export_logits`.
- `--test` also exports the test logits. It refuses if they already exist, so use it only on final models.
- [benchmark.py](benchmark.py) times batch-1 inference on 100 val clips with `tsl.metrics.measure_latency`.
  - Loading and preparation are outside the timer; MediaPipe is measured separately.
  - It uses ONNX Runtime when `best.onnx` exists.
  - `checkpoint_id` is the SHA-256 of `best.pt`, so it matches the score command.

## Distillation

Done in [fusion/](../../fusion/README.md) with Pipeline A as teacher (alpha 0.7, T 2): 85.43% ± 0.91 test top-1. The mechanism:

Set `distill.teacher` to a `.npy` of shape `(3327, 184)`. Each row holds the teacher's probabilities, softened at `distill.temperature` (2), for one train clip. Rows are in `tsl.data.load_split("train")` order (`video_id` order). The loss is `alpha · T² · KL + (1 - alpha) · CE` with alpha 0.7.

## Web demo

Backend `c_light` is registered in [web/predictor.py](../../web/predictor.py). After training, change the C entry in [web/models.json](../../web/models.json):

```json
{"id": "c_light", "name": "C: light real-time", "input": "keypoints",
 "config": "configs/c_light.yaml", "backend": "c_light",
 "checkpoint": "checkpoints/c_light_v2/best.onnx", "default": true}
```

The checkpoint can be `.onnx` (onnxruntime, faster) or `.pt` (torch). A relative path is read from the repo root. The app reads `joints` and `frames` from the YAML.

## Testing without real keypoints

```bash
python -m pipelines.c_light.make_fake_keypoints --out /tmp/fake_tsl --fraction 0.25
python -m tsl.metrics prepare --manifest /tmp/fake_tsl/manifest.json   # throwaway, for exports only
TSL_DATA_ROOT=/tmp/fake_tsl python -m pipelines.c_light.train --manifest /tmp/fake_tsl/manifest.json \
    --set epochs=30 run_name=fake
```

The fake cache uses the real format, already narrowed to one joint set to save disk. Each class gets its own hand path.

On a quarter of the train clips, 30 epochs reach about 78% val top-1 in 15 s on an M-series CPU. Fake numbers say nothing about real accuracy. Never point `--out` at the real data root, and never give a throwaway manifest to the scorer's real `results/runs.csv`.

## Speed vs accuracy (val, CPU)

Sweep of 2026-12-08 with [sweep.py](sweep.py). Each run changes one setting from the old default (cnn1d, embed 192, 3 blocks, kernel 5, 32 frames, upper68):

```bash
python -m pipelines.c_light.sweep train                  # GRID in sweep.py; skips finished runs
python -m pipelines.c_light.sweep train --only c_sweep_f48 --seeds 1 2
python -m pipelines.c_light.sweep collect                # -> TSL_DATA_ROOT/sweeps/c_light/results.csv
```

Validation only. No test logits, nothing in `results/runs.csv`. Times are batch-1 dev timings (median of 20 val clips, MacBook arm CPU, 8 cores), not the official `benchmark.py` number.

| Config | Seeds | Val top-1 % (mean, min-max) | Params | ONNX ms/clip |
|---|---|---|---|---|
| **frames=48 (new default)** | 3 | **81.84** (80.56-83.12) | 240,376 | 0.4-0.7 |
| kernel=3 | 3 | 81.41 (80.56-82.05) | 239,224 | 0.4-0.6 |
| old default (frames=32) | 3 | 80.63 (79.06-81.41) | 240,376 | 0.3-0.6 |
| embed_dim=256 | 1 | 81.84 | 369,592 | 0.4-0.5 |
| frames=24 | 1 | 81.84 | 240,376 | 0.3 |
| kernel=7 | 1 | 81.62 | 241,528 | 0.3-0.5 |
| blocks=4 | 1 | 81.20 | 279,160 | 0.5-0.6 |
| blocks=2 | 1 | 80.98 | 201,592 | 0.2 |
| frames=48 kernel=3 | 1 | 80.98 | 239,224 | 0.6 |
| joints=mp75 | 1 | 79.91 | 245,752 | 0.4 |
| embed_dim=128 | 1 | 79.06 | 135,736 | 0.2-0.5 |
| gru (hidden 192, 2 layers) | 1 | 79.06 | 533,368 | 0.9-1.3 |
| embed_dim=96 | 1 | 76.92 | 92,632 | 0.2 |
| gru (hidden 128, 1 layer) | 1 | 74.79 | 200,568 | 0.2-0.5 |

How the default was chosen:

- Every config runs in 0.2-1.3 ms per clip in ONNX Runtime, far under the 2 ms budget. MediaPipe takes tens of ms per frame, so the model's speed does not decide anything here.
- Among configs within that budget, pick the best mean val top-1. Configs within 1 point of each other are a tie, and the tie goes to the smaller, faster one.
- One seed is not enough. The same config moves 2.3-2.6 points between seeds. For example, frames=48 scored 83.12 at seed 0 but averages 81.84.
- frames=48 beats the old default by 1.2 points on the 3-seed mean, with the same parameters. That is just over the 1-point rule and the seed ranges overlap, so it is a small win, not a clear one. kernel=3 (+0.8) counts as a tie.
- Ruled out: smaller embeddings (-2.4 to -4.5), both GRUs (worse and slower than cnn1d), and mp75 (-1.5; the face points in upper68 help).
- Timing noise is up to 2x between runs of the same model, so differences under about 0.3 ms mean nothing.

MediaPipe time is separate (the web demo shows it).
