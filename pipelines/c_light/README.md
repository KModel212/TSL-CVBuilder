# Pipeline C: light real-time keypoint model

Owner: Denchanon

A small model on MediaPipe keypoints that is fast enough for the live demo (proposal Section 6).
It is also the student in distillation (Section 7b).

```bash
pip install -e ".[skeleton,dev,light]"
python -m pipelines.c_light.train --config configs/c_light.yaml                  # train + val
python -m pipelines.c_light.train --set model=gru run_name=c_light_gru           # GRU instead
python -m pipelines.c_light.export_onnx --checkpoint $TSL_DATA_ROOT/checkpoints/c_light_cnn/best.pt
python -m pytest tests/test_c_light.py
```

Write findings in the proposal (Section 9) and one row per kept run in `results/runs.csv` (`--log --note "..."`).

## Input

Under `TSL_DATA_ROOT/keypoints/mediapipe/`:

| File | Content |
|---|---|
| `<video_id>.npy` | float32 `(T, 75, 4)`: x, y, z, confidence for every frame. Layout from [web/keypoints.py](../../web/keypoints.py): 0-32 pose, 33-53 left hand, 54-74 right hand. Missing points are all zeros. |
| `sizes.json` | `{video_id: [width, height]}` of the source videos. Make it with `python -m pipelines.c_light.video_sizes --videos <folder of MP4s>`. |

Why `sizes.json`: x and y are fractions of the frame width and height. TSL-ONE-S clips are portrait and differ in size (about 300-500 × 500-680 px), while the webcam is landscape. Without the aspect ratio, shapes would be stretched differently in training and in the demo.

Clips with no `.npy` are skipped and their IDs printed (record them in `docs/data_check.md`).

## What the model sees

[features.py](features.py) does the same steps in training and in the demo:
1. Take `frames` (32) frames spread evenly over the clip. In training, first a random 80-100% window.
2. Multiply x and z by the aspect ratio. Centre on the shoulder midpoint and divide by shoulder width. Points below `conf_threshold` become zeros.
3. Training only ([dataset.py](dataset.py)): rotation ±15°, scale 0.85-1.15, shear ±0.15, drop a hand (10%). No horizontal flip.
4. Per frame: x, y of 67 points (pose 0-24 + both hands) plus their motion, plus one "hand seen" flag per hand: 270 numbers.

The feature settings are saved in each checkpoint and ONNX file, so the demo always uses the same ones as training.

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
- `--test` evaluates the test set and saves its logits. It refuses to run if they already exist (`--force` to override). Only use it on final models.
- Logits are saved to `logits/c_<owner>_seed<n>_{val,test}_logits.npy`. Rows follow the full split order of `tsl_one_s_dataset.json`; clips with no keypoints are NaN rows.

## Distillation (day 6)

Set `distill.teacher` to a `.npy` of shape `(3327, 184)`. Each row holds the teacher's probabilities, softened at `distill.temperature` (2), for one train clip, in train split order (JSON order: gloss, then instance; see [split.py](split.py)). The loss is `alpha · T² · KL + (1 - alpha) · CE` with alpha 0.7.

## Web demo

Backend `c_light` is registered in [web/predictor.py](../../web/predictor.py). After training, change the C entry in [web/models.json](../../web/models.json):

```json
{"id": "c_light", "name": "C: light real-time", "input": "keypoints",
 "config": "configs/c_light.yaml", "backend": "c_light",
 "checkpoint": "checkpoints/c_light_cnn/best.onnx", "default": true}
```

The checkpoint can be `.onnx` (onnxruntime, faster) or `.pt` (torch). A relative path is read from the repo root. The app passes the webcam frame size to `predict` for the aspect ratio.

## Testing without real keypoints

```bash
python -m pipelines.c_light.make_fake_keypoints --out /tmp/fake_tsl --fraction 0.25
python -m pipelines.c_light.train --data-root /tmp/fake_tsl --set epochs=30 run_name=fake
```

Each class gets its own hand path, so val top-1 should climb far above chance (1/184). On a quarter of the clips, 30 epochs reach about 90% in 25 s on an M-series CPU. Fake numbers say nothing about real accuracy. Never point `--out` at the real data root.

## Speed (fake checkpoint, batch 1, MacBook arm CPU)

| Model | Params | torch ms/clip | ONNX Runtime ms/clip |
|---|---|---|---|
| cnn1d | 239,608 | 0.55 | 0.30 |
| gru | 532,600 | 1.14 | 0.66 |

MediaPipe time is separate (the web demo shows it).
