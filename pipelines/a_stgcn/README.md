# Pipeline A: multi-stream ST-GCN

Owner: @NoHaxJustTuL

The model, dataset and training entry point are scaffolds marked TODO. The planned
training command is:

```sh
python -m pipelines.a_stgcn.train --config configs/a_stgcn.yaml
```

Use `data/manifests/evaluation-confirmed.json` for split membership, class indices
and clip order. Follow the [shared scoring guide](../../docs/scoring.md) for
logit exports, validation selection and final test reporting.

The scoring CLI logs kept runs to `results/runs.csv` automatically. Python
callers use `score(...)` followed by `save_result(...)`; do not manually append
duplicate rows. Record findings in proposal Section 9.1. Fusion is deferred.
