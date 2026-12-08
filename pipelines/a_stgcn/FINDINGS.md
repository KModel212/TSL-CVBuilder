# Pipeline A findings: multi-stream ST-GCN (proposal Section 9.1)

Owner: @NoHaxJustTuL. Results as of 2026-12-08.

The final model is a weighted ensemble of 4 ST-GCN streams on MediaPipe keypoints. Over 3 seeds it scores
**88.14 ± 0.74% test top-1** and **96.45 ± 0.48% test top-5**. Test inference ran once per seed on the
official split (357 test clips). Both published TSL-ONE-S baselines are lower: SPOTER 80.8% and I3D 79.7%
test top-1.

## Final results

| Seed | Ensemble weights (joint / bone / joint motion / bone motion) | Val top-1 | Test top-1 | Test top-5 |
|---|---|---|---|---|
| 0 | 0.4 / 0.0 / 0.2 / 0.4 | 88.25 | 88.80 | 96.64 |
| 1 | 0.3 / 0.2 / 0.2 / 0.3 | 88.03 | 88.52 | 96.92 |
| 2 | 0.0 / 0.2 / 0.3 / 0.5 | 87.18 | 87.11 | 95.80 |
| Mean ± std (population) | | 87.82 ± 0.46 | 88.14 ± 0.74 | 96.45 ± 0.48 |

- Size: 8.44M parameters in total, about 2.1M per stream.
- Model latency: 17.2 ms per clip at batch size 1, all 4 streams, on an Apple M5 (MPS).
- Keypoint extraction: 629 ms per clip from raw MP4, MediaPipe Holistic on the M5 CPU (100 val clips). This
  dominates the end-to-end time.
- Logs: every row is in `results/runs.csv`. The seed summary is `evaluation/A_test_summary.json` under
  `TSL_DATA_ROOT`.

## What I tried

- Data: the 68 upper-body MediaPipe Holistic joints (`upper68`), resampled to 32 frames, on the shared
  manifest (3,327 / 468 / 357).
- Network: 6 ST-GCN blocks (64-64-128-128-256-256), temporal kernel 9, learnable adjacency.
- Training: AdamW at learning rate 1e-3 with weight decay 0.05, a one-cycle schedule, 80 epochs, batch size
  64.
- Regularisation: dropout 0.3, label smoothing 0.1, and MixUp on 50% of batches.
- Augmentation: rotation ±15°, scale 0.85–1.15, shear 0.15, temporal crop 80–100% and hand dropout 0.1.
  There are no horizontal flips.
- Streams: joint, bone, joint motion and bone motion, each trained with seeds 0, 1 and 2 (12 runs).
  - 10 runs trained on a Kaggle T4 at about 23 s per epoch, or 31 min per run.
  - The joint and bone runs for seed 0 trained on the M5 at about 37 s per epoch.
- Ensemble: per seed, the streams' softmax scores are averaged. The weights are grid-searched in steps of 0.1
  on validation only.
- Hyperparameters: the config is the proposal's starting values, unchanged. There was no hyperparameter
  search.

## What worked

| Stream | Val top-1, best epoch (seeds 0 / 1 / 2) | Mean |
|---|---|---|
| joint | 86.54 / 86.32 / 84.62 | 85.83 |
| bone motion | 86.32 / 85.04 / 85.04 | 85.47 |
| bone | 83.97 / 84.40 / 83.76 | 84.04 |
| joint motion | 80.56 / 80.56 / 81.84 | 80.99 |
| 4-stream ensemble | 88.25 / 88.03 / 87.18 | 87.82 |

- **Ensemble gain:** the ensemble adds 1.7–2.1 points of val top-1 over the best single stream for each
  seed.
- **Strongest streams:** joint and bone motion. Joint motion is the weakest alone, but it still gets 0.2–0.3
  weight in every seed.
- **Stable results:** seeds agree to within 1.7 points per stream.
- **No validation overfit:** test (88.14) is slightly above validation (87.82), so choosing the weights on
  validation did not overfit in a way that shows on test.

## What did not

- **Weights change by seed.** Every seed drops a different stream to 0 or near it. The weight search is partly
  fitting noise in 468 val clips, so the exact weights mean little.
- **Training plateaus.** Val accuracy stops improving after about epoch 50, and the last 30 epochs add under
  1–2 points. 50 epochs would save about 35% of the compute.
- **Missing keypoints.** 4 training clips have no keypoint data and were skipped: `01_08_0266`,
  `15_08_0267`, `16_01_0020` and `16_01_0028`.

## Hardest signs

Errors are counted across the 3 seeds. 47 of 184 classes have at least one test error; the other 137 are
always correct. The same pairs of similar signs are confused on validation and on test:

| Confused pair (both directions) | Errors: val, test | Likely reason |
|---|---|---|
| Aunt ↔ Uncle (father's / mother's younger sibling) | 12, 2 | Kinship signs that differ in a small detail |
| Grandmother ↔ Grandma | 11, 4 | Near-synonyms, possibly signed alike |
| u ↔ ee | 9, 4 | Fingerspelled vowels with similar hand shapes |
| Chicken egg ↔ Duck egg | 9, 5 | Shared "egg" sign; only the modifier differs |
| Great-grandmother ↔ Great-grandfather | 7, 4 | Differ mainly in the gender marker |

Counts are summed over 3 seeds; most classes have 3 val and 2 test clips per seed. Wrestling is read as Judo in all 6 of its
validation predictions. On test, Train Night Market (6 of 6) and Great-grandmother (6 of 6) are wrong in every
seed, and Dor Dek is read as One 4 times.
Most of these pairs differ in finger detail or a small part of the motion, which a 32-frame upper-body
skeleton may blur.

## Next steps

- Keep this model as Pipeline A's frozen result. Any further change counts as a new model and needs its own
  validation and disclosed test run.
- For fusion (A + B), use the saved logits `A_NoHaxJustTuL_seed<n>_{val,test}`.
- Measure keypoint quality with whole-body keypoints (RTMW) if they get extracted. The finger-detail errors
  above are the cases most likely to gain.
- Optional: a hand-only stream, or 48 or 64 frames, aimed at the fingerspelling and kinship confusions. Each
  would also cut training to about 50 epochs.
