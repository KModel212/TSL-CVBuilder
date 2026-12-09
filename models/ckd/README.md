# CKD weights: Pipeline C student distilled from Pipeline A

These are ONNX exports of the distilled student `CKD` (c_light_v2 trained with A as teacher, alpha 0.7, T 2), one per seed. Training, scoring and caveats are in [fusion/README.md](../../fusion/README.md).

| File | Seed | Val top-1 | Test top-1 | Test top-5 | SHA-256 (this file) | Scored `checkpoint_id` (source best.pt) |
|---|---|---|---|---|---|---|
| `ckd_a70_t2_seed0.onnx` | 0 | 83.33 | 86.55 | 98.04 | `93fddc54…e92dbaa0` | `fcb2ad6a…d2eabeeb` |
| `ckd_a70_t2_seed1.onnx` | 1 | 82.69 | 85.43 | 97.76 | `6a2c96e6…77b8e527` | `ec2f0eba…a767f4e1` |
| `ckd_a70_t2_seed2.onnx` | 2 | 83.33 | 84.31 | 97.48 | `201d4536…ef9fcfaf` | `534a938c…e230be48` |

- **Input:** `(1, 48, 274)` features from `pipelines.c_light.features` on keypoints prepared with `tsl.keypoints.prepare()` (upper68). **Output:** 184 logits in `tsl.data.classes()` order. The feature settings and labels are stored in the model metadata (`tsl_c_light`), and the web demo reads them from there.
- **Source:** these files are the `best.onnx` exports of the scored `best.pt` checkpoints. Only the exporter's debug strings, which held local file paths, were removed; the outputs are identical (max difference 0.0). The `best.pt` files are not published. The scored `checkpoint_id` is the SHA-256 of `best.pt`, so it differs from this file's hash.
- **Speed:** 0.29–0.52 ms per clip in ONNX Runtime on an Apple M5 CPU (batch 1). MediaPipe extraction takes about 629 ms per clip on the same machine.

The web demo registers seed 0 as the `ckd` entry of `web/models.json` and opens on it. Seed 0 ties seed 2 for best validation top-1 (83.33); it was not picked by test score. To try another seed, change that entry's `checkpoint` (a relative path is read from the repo root).

Trained on TSL-ONE-S under the dataset owner's terms. No videos or frames are included.
