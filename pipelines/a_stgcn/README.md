# Pipeline A: multi-stream ST-GCN

Owner: @NoHaxJustTuL

An ST-GCN with a learnable adjacency on the shared MediaPipe keypoints
(`upper68` by default). One model is trained per stream (joint, bone, joint motion,
bone motion) and seed. The scored model is the stream ensemble: the streams' softmax
scores averaged with weights chosen on validation.
The scored weights (3 seeds) are published in
[models/a_stgcn/](../../models/a_stgcn/README.md).

| File | What it does |
|---|---|
| `graph.py` | Skeleton edges, bone parents and the ST-GCN adjacency for `upper68` / `mp75` |
| `dataset.py` | Loads prepared keypoints (`tsl.keypoints`), augments, builds the 4 streams |
| `model.py` | ST-GCN (`build_model(cfg, num_classes)`) |
| `train.py` | Trains one stream and seed; resumes from `last.pt`; `best.pt` on validation |
| `ensemble.py` | Picks the stream weights on validation |
| `evaluate.py` | Freezes the ensemble: exports logits, measures latency, scores and logs |
| `time_keypoints.py` | Times MediaPipe extraction on raw clips (for `--keypoint-ms`) |
| `plot_log.py` | Plots training curves (validation accuracy, training loss) to a PNG |

Settings are in [configs/a_stgcn.yaml](../../configs/a_stgcn.yaml) (starting values
are [GUESS]). Override any of them on the command line with `key=value`.

## Before you start

- The shared manifest `data/manifests/evaluation-confirmed.json` and the keypoint
  cache (`TSL_DATA_ROOT/keypoints/mediapipe/`, or `TSL_KEYPOINTS_DIR`) must exist.
- Outputs go under `TSL_DATA_ROOT`: `checkpoints/`, `logits/`, `evaluation/`.

## 1. Train (validation only)

```sh
python -m pipelines.a_stgcn.train --stream joint --seed 0
python -m pipelines.a_stgcn.train --stream joint --seed 0 epochs=40 frames=48   # overrides
```

Each run writes `checkpoints/a_stgcn_<stream>_seed<seed>/` with `log.csv`,
`last.pt`, `best.pt` and the best model's validation logits. If a session dies, run
the same command again to resume. A changed config is refused: use a new
`run_name=` instead. Train every stream in `streams` for each seed (0, 1, 2).

### Training on Colab

[notebooks/colab_a_stgcn.ipynb](../../notebooks/colab_a_stgcn.ipynb) trains the
streams and seeds on a Colab GPU (T4). First put `mediapipe-keypoints-*.zip` and
`evaluation-confirmed.json` in a private `My Drive/TSL-data/` folder, then run all cells.
Checkpoints go to `My Drive/TSL-data/checkpoints/`. After a disconnect, run all cells
again: finished runs are skipped and unfinished ones resume from `last.pt`. Copy the
run folders into your local `TSL_DATA_ROOT/checkpoints/` afterwards.

### Training on Kaggle

[notebooks/kaggle_a_stgcn.ipynb](../../notebooks/kaggle_a_stgcn.ipynb) trains the
streams and seeds on a Kaggle GPU. Attach the team's **private** dataset holding the
keypoint cache zip and `evaluation-confirmed.json` (caches only, never videos).
Run it with *Save & Run All (Commit)*. Then download `a_stgcn_runs.zip`, unzip it into
`TSL_DATA_ROOT/checkpoints/`, and continue below on your own machine. To resume a
session that died, attach the earlier output as an input.

Plot any runs with
`python -m pipelines.a_stgcn.plot_log a_stgcn_joint_seed0 [...] --output curves.png`.

## 2. Choose stream weights (validation)

```sh
python -m pipelines.a_stgcn.ensemble --seed 0
```

This writes `checkpoints/a_stgcn_ensemble_seed0/weights.json` and prints each
stream's validation top-1 and the ensemble's.

## 3. Freeze and score

Measure keypoint extraction on raw clips once per machine:

```sh
python -m pipelines.a_stgcn.time_keypoints --videos-dir TSL-ONE-S --hardware "..." --output $TSL_DATA_ROOT/evaluation/keypoint_timing.json
```

Then score validation, and finally test **once per seed**:

```sh
python -m pipelines.a_stgcn.evaluate --split val  --seed 0 --hardware "..." --keypoint-timing $TSL_DATA_ROOT/evaluation/keypoint_timing.json
python -m pipelines.a_stgcn.evaluate --split test --seed 0 --hardware "..." --keypoint-timing $TSL_DATA_ROOT/evaluation/keypoint_timing.json --confirm-test
```

`evaluate.py` exports logits as `A_NoHaxJustTuL_seed<n>_{val,test}`, writes
`benchmark.json` (batch 1, all streams) and a complete final report to
`evaluation/A_NoHaxJustTuL_seed<n>/`, and updates `results/runs.csv`. Do not
append rows by hand. Test needs the saved validation report and is locked to it;
see the [scoring guide](../../docs/scoring.md). Disclose any extra test run with
`--test-run-count` / `--test-run-note`. Summarize seeds with
`python -m tsl.metrics summarize`.

Findings (proposal Section 9.1) are in [FINDINGS.md](FINDINGS.md). Fusion is deferred.
