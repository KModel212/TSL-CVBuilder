# Pipeline B: RGB video model

Owner: @KModel212 (Member 2)

The Colab RGB baseline experiment has been completed; results are recorded below.
The model, dataset and training entry point in this branch remain scaffolds marked
TODO; the experiment's implementation has not been integrated here. The planned
training command is:

```sh
python -m pipelines.b_rgb.train --config configs/b_rgb.yaml
```

Use `data/manifests/evaluation-confirmed.json` for split membership, class indices
and clip order. Follow the [shared scoring guide](../../docs/scoring.md) for
logit exports, validation selection and final test reporting.
Use `KModel212` as the owner token in this pipeline's scoring artifacts.

The scoring CLI logs kept runs to `results/runs.csv` automatically. Python
callers use `score(...)` followed by `save_result(...)`; do not manually append
duplicate rows. Record findings in proposal Section 9.2. Fusion and teacher
probability generation are deferred.

## RGB baseline experiment — 9 December 2026

The RGB baseline experiment has been completed in Colab using
`colab_b_rgb.ipynb`: Kinetics-pretrained R3D-18, 16 frames at 112 px,
seed 0, 25 completed epochs on a Tesla T4. The recorded run is
`b_rgb_r3d18_colab_seed0`.

| Checkpoint | Epoch | Validation Top-1 | Validation Top-5 |
| --- | --- | --- | --- |
| `best.pt` | 23 | **64.96% (304/468)** | **89.74% (420/468)** |
| `last.pt` | 25 | 63.25% | 90.81% |

The best checkpoint was selected by validation Top-1. Its scores were also
confirmed by the notebook's subsequent shared validation evaluation on all
468 validation clips across 184 classes. Last-checkpoint scores come from
the final epoch log. These are single-seed validation results; the notebook
does not run test inference or report test accuracy.

The baseline accuracy is below the project's intended target, so this RGB
checkpoint may be excluded from a future ensemble. Selection remains
undecided: no ensemble comparison has established whether it helps or hurts.
Keep this run as an experimental baseline. Fusion and distillation remain
deferred.

Evidence: saved outputs in the user-supplied `colab_b_rgb.ipynb`, inspected
on 9 December 2026 (notebook SHA-256:
`d60d5563fff03cade76da027056e38e6cd4cab415108cfef43abcc210c0902a3`).
Checkpoints and the validation report remain in the private Drive run folder
`TSL-CVBuilder-runs/b_rgb_r3d18_colab_seed0/`.
Full report provenance, checkpoint hash and benchmark values were not
independently inspected from Drive for this documentation update.
