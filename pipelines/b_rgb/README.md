# Pipeline B: RGB video model

Owner: @KModel212 (Member 2)

The model, dataset and training entry point are scaffolds marked TODO. The planned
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
