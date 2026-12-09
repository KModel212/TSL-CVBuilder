# Pipeline A weights: 4-stream ST-GCN (upper68)

The scored Pipeline A models, one per seed. Each seed is an ensemble of four ST-GCN streams (`joint`, `bone`, `joint_motion`, `bone_motion`) combined as `log(Σ wᵢ · softmax(logitsᵢ))` with weights chosen on validation. Training, ensembling and scoring are in [pipelines/a_stgcn/README.md](../../pipelines/a_stgcn/README.md).

| Seed | Ensemble weights (j, b, jm, bm) | Val top-1 | Test top-1 | Test top-5 | Scored `checkpoint_id` |
|---|---|---|---|---|---|
| 0 | 0.4, 0.0, 0.2, 0.4 | 88.25 | 88.80 | 96.64 | `2548dedc…e0a6b012` |
| 1 | 0.3, 0.2, 0.2, 0.3 | 88.03 | 88.52 | 96.92 | `0c63545f…5fdb79cf` |
| 2 | 0.0, 0.2, 0.3, 0.5 | 87.18 | 87.11 | 95.80 | `0dfdb56f…124a0d35` |

## Layout

The folder mirrors `TSL_DATA_ROOT/checkpoints/`, so it can be used as `--runs-root` as is:

- `a_stgcn_<stream>_seed<N>/best.pt`: the val-chosen checkpoint, unmodified. A dict with `model` (state dict), `metric` (val top-1) and `extra` (epoch, val counts). No optimizer state and no local paths. `last.pt` is not published.
- `a_stgcn_<stream>_seed<N>/config.yaml`, `classes.json`: the run config the model is built from, and the 184 classes in `tsl.data.classes()` order.
- `a_stgcn_ensemble_seed<N>/weights.json`: the stream weights and the validation results they were chosen on.

Because the files are byte-identical to the scored ones, `checkpoint_id` (a fingerprint of each stream's `best.pt` SHA-256 plus the ensemble weights) reproduces exactly.

## Use

```python
import torch
from pathlib import Path
from pipelines.a_stgcn.evaluate import Ensemble

model = Ensemble({"run_name": "a_stgcn"}, seed=0, runs_root=Path("models/a_stgcn"), device=torch.device("cpu"))
logits = model(model.inputs(clip))  # clip: (T, J, 4) from tsl.keypoints.prepare(..., "upper68")
```

**Input:** MediaPipe keypoints prepared with `tsl.keypoints.prepare()` (upper68, 32 frames). **Output:** 184 log-probabilities in `tsl.data.classes()` order. 8,441,312 parameters per seed (all four streams). About 17 ms per clip on an Apple M5 (MPS, batch 1); MediaPipe extraction takes about 629 ms per clip on the same machine.

These checkpoints are not for re-scoring the test split: test inference was run once per seed (docs/scoring.md). Re-scoring the saved logits is fine.

Trained on TSL-ONE-S under the dataset owner's terms. No videos or frames are included.
