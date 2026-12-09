# Final stage: distilling A into C, and fusing A + C

Proposal Section 7b. Distillation is done. Fusing A + C has not started ([fuse.py](fuse.py) is a placeholder).

## Distilled student (CKD)

Ran by NoHaxJustTuL on 2026-12-09 on an Apple M5 MacBook (16 GB). Scoring tokens: pipeline `CKD`, owner `NoHaxJustTuL`.

**Result.** The c_light_v2 student trained with Pipeline A as teacher gets **85.43% ± 0.91 test top-1** (97.76% ± 0.23 top-5, mean ± SD over seeds 0, 1 and 2). Plain c_light_v2 gets 83.47% ± 0.69 (95.99% ± 0.35 top-5). The architecture and run-time cost are unchanged: 240,376 parameters, 0.29–0.52 ms per clip in ONNX Runtime on the M5 CPU. MediaPipe extraction (629 ms per clip on the M5) still dominates the live demo.

| Model | Val top-1 | Test top-1 | Test top-5 | ms / clip | Params |
|---|---|---|---|---|---|
| A (teacher, 4-stream ST-GCN, per seed) | 87.82 ± 0.46 | 88.14 ± 0.74 | 96.45 ± 0.47 | 17.0 (MPS) | 8,441,312 |
| C c_light_v2 (no teacher) | 81.84 ± 1.05 | 83.47 ± 0.69 | 95.99 ± 0.35 | 0.40 (M3 CPU) | 240,376 |
| **CKD (C + A teacher, alpha 0.7, T 2)** | **83.12 ± 0.30** | **85.43 ± 0.91** | **97.76 ± 0.23** | **0.43 (M5 CPU)** | 240,376 |

The published ONNX weights are in [models/ckd/](../models/ckd/README.md). All rows use the shared manifest and are logged in `results/runs.csv`. The C baseline was trained on a MacBook Air M3, and CKD on the M5, with the same code and seeds. Test inference ran once per CKD seed. The signer caveat from the README applies: the split is signer-disjoint per sign, not globally.

## How it works

1. **Teacher** ([distill_teacher.py](distill_teacher.py)). It runs each seed's frozen A ensemble (the same 4 streams and val-chosen weights that `pipelines.a_stgcn.evaluate` scores) on the train split, averages the three seeds' probabilities, and saves `softmax(log p / T)` for T = 1, 2 and 4.
   - Rows follow `tsl.data.load_split("train")`.
   - The 4 train clips without keypoints (`01_08_0266`, `15_08_0267`, `16_01_0020`, `16_01_0028`) get uniform rows. C skips those clips, so the rows are never used.
   - The export takes about 4 minutes on MPS.
2. **Student** ([distill.py](distill.py)). It trains `configs/c_light.yaml` unchanged, with `distill.*` overrides, through `pipelines.c_light.sweep.train`. The loss is `alpha · T² · KL + (1 − alpha) · CE` ([pipelines/c_light/train.py](../pipelines/c_light/train.py)). Each run takes about 3.5 minutes on the M5 CPU.

```bash
python -m fusion.distill_teacher                                   # -> $TSL_DATA_ROOT/teachers/A_seedavg/
python -m fusion.distill train --alpha 0.5 0.7 0.9 --temperature 2   # 3 seeds each
python -m fusion.distill train --alpha 0.7 --temperature 1 4
python -m fusion.distill collect                                   # -> $TSL_DATA_ROOT/sweeps/ckd/results.csv
python -m pytest tests/test_distill.py
```

Final scoring (per seed `s`, run `ckd_a70_t2_s$s`):
1. Run `pipelines.c_light.train --test` with the same `--set` values to export the test logits once.
2. Run `pipelines.c_light.export_onnx`, then `pipelines.c_light.benchmark --out $TSL_DATA_ROOT/evaluation/CKD_NoHaxJustTuL_seed$s/benchmark.json`.
3. Run `python -m tsl.metrics score ... --pipeline CKD --owner NoHaxJustTuL --final --keypoint-ms 629.32090827`, val first, then test with `--validation-report`.

## Sweep (validation only)

| alpha | T | Val top-1 % mean (min–max), 3 seeds | vs c_light_v2 |
|---|---|---|---|
| 0.9 | 2 | 83.26 (83.12–83.33) | +1.42 |
| **0.7** | **2** | **83.12 (82.69–83.33)** | **+1.28** |
| 0.7 | 4 | 83.05 (81.84–83.76) | +1.21 |
| 0.5 | 2 | 82.91 (82.48–83.76) | +1.07 |
| 0.7 | 1 | 81.05 (80.34–82.26) | −0.79 |

- **Which config was chosen.** Following Pipeline C's rule, configs within 1 point are a tie, and the tie went to the proposal's starting values (alpha 0.7, T 2).
- **The gate.** Before any test inference, the student had to beat c_light_v2 by at least 1 val point. It did, by 1.28.
- **Temperature matters.** T = 1 is worse than no teacher. At T = 1 the in-sample teacher is nearly a hard label, smoothed by A's own label smoothing. At T ≥ 2 the other classes carry weight.
- **Seed spread.** Distillation narrowed the spread across seeds. At alpha 0.7, T 2 the val range is 0.64 points, against 2.56 for c_light_v2.

## Caveat: the teacher is in-sample

A was trained on the same train clips:
- On those clips it gets 99.97% top-1, with a mean top probability of 0.91.
- On val it gets 87.6%, with a mean top probability of 0.68.

So the soft targets are more confident than A would be on unseen clips (see `$TSL_DATA_ROOT/teachers/A_seedavg/meta.json`). An out-of-fold teacher would avoid this:
- Retrain A in 5 folds × 4 streams = 20 runs.
- That takes about 10 h on a Kaggle T4, or about 16 h on the M5. Using 50 epochs cuts about 35%.

It was held in reserve in case this result was weak. It is optional now.
