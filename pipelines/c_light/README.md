# Pipeline C: light real-time keypoint model

Owner: @Denchanon (Member 3)

The model, dataset, training and ONNX export entry points are scaffolds marked
TODO. The planned training command is:

```sh
python -m pipelines.c_light.train --config configs/c_light.yaml
```

Use `data/manifests/evaluation-confirmed.json` for split membership, class indices
and clip order. Follow the [shared scoring guide](../../docs/scoring.md) for
logit exports, validation selection and final test reporting. Use `Denchanon` as
the owner token in this pipeline's scoring artifacts.

The scoring CLI logs kept runs to `results/runs.csv` automatically. Python
callers use `score(...)` followed by `save_result(...)`; do not manually append
duplicate rows. Record findings in proposal Section 9.3. Distillation is deferred;
the webcam demo remains a scaffold.
