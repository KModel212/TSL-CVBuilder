# Pipeline C error analysis (validation)

What `c_light_v2` gets wrong, and why. Validation only: no test logits were read, so none of this can leak into tuning. Results come from [error_analysis.py](error_analysis.py). The test-split analysis of the final runs, done after the models were final, is in [ERROR_ANALYSIS_TEST.md](ERROR_ANALYSIS_TEST.md).

```bash
python -m pipelines.c_light.error_analysis --runs c_diag_seed0 c_diag_seed1 c_diag_seed2
# full results: TSL_DATA_ROOT/evaluation/c_error_analysis.json
```

## Summary

- **Most errors are near-identical sign pairs**, mostly within one topic: kinship terms, Thai vowels, egg types, racket sports. Keypoint quality is not the cause.
- **13.7% of validation clips (64 of 468) are wrong on all 3 seeds.** Pipeline A also always gets 38 of those 64 wrong, so they are hard for skeleton models in general.
- **Distillation (CKD) mostly made C stable across seeds.** On the 50 clips where C changes with the seed, CKD lifts accuracy from 53% to 69%. It gets only 7% of C's always-wrong clips right.
- **C is underconfident.** Mean confidence is 0.55 against 81% accuracy. A confidence threshold of 0.5 keeps 61% of clips at 94.6% accuracy, which is useful for the live demo.

## Setup

- **Models:** the final C config (`configs/c_light.yaml`: cnn1d, 48 frames, upper68), seeds 0, 1 and 2.
- **Retrained, not the official runs.** The official C checkpoints are on Denchanon's machine, so the same config was retrained as `c_diag_seed{0,1,2}`, validation logits only.
  - Val top-1: 82.05 / 81.41 / 80.34 (mean 81.27). The official runs had a mean of 81.84 ± 1.05.
  - The gap is about the size of the seed spread, so these runs stand in for C. They are not in `results/runs.csv` and have no test logits.
- **Comparison models:** A (4-stream ST-GCN, val top-1 87.8 mean) and CKD (C distilled from A, 83.1 mean). Both use their final runs' saved validation logits.
- **Counting:** errors are counted over all 3 seeds (263 in total), so one clip can count up to 3 times. On 468 clips, one clip is 0.21 points.

## Stability across seeds

| Seeds correct (of 3) | Clips |
|---|---|
| 3 | 354 |
| 2 | 29 |
| 1 | 21 |
| 0 | 64 |

The 50 clips in the middle rows explain the 2–3 point swings between seeds that [FINDINGS.md](FINDINGS.md) reports. Averaging the 3 seeds' probabilities gives 82.26.

## By topic

The topic is the middle part of the video ID. The topic names are ours. Accuracy is the mean over 3 seeds.

| Topic | Clips | Classes | C | A | CKD | C errors within topic |
|---|---|---|---|---|---|---|
| numbers | 33 | 11 | 96.0 | 100.0 | 100.0 | 100% (of 4) |
| alphabet | 147 | 49 | 87.1 | 93.2 | 87.1 | 79% |
| food | 36 | 12 | 84.3 | 79.6 | 86.1 | 94% |
| countries | 24 | 12 | 83.3 | 95.8 | 83.3 | 0% |
| gender | 18 | 9 | 83.3 | 94.4 | 81.5 | 11% |
| places | 74 | 37 | 75.7 | 85.6 | 77.9 | 24% |
| sports | 52 | 26 | 73.1 | 80.8 | 76.3 | 67% |
| family | 84 | 28 | 73.0 | 79.8 | 77.4 | 68% |

- Family, sports and places are the weak topics.
- C beats A only on food.
- A's largest gains over C are on countries (+12.5), gender (+11.1), places (+9.9) and alphabet (+6.1).

## Confusions

58% of errors go to a sign in the same topic. Errors are spread over 120 different pairs, and the 20 most common pairs make up 39% of them.

| Pair | Errors (3 seeds) |
|---|---|
| Aunt (Father's younger brother or sister) ↔ Uncle (Mother's younger brother or sister) | 11 |
| Grandmother ↔ Grandma | 11 |
| u ↔ ee | 9 |
| aii ↔ ai | 8 |
| Great-grandmother ↔ Great-grandfather | 6 |
| Aunt (Mother's or father's older sister) ↔ Grandfather | 6 |
| Chicken egg ↔ Duck egg | 6 |
| Chicken egg ↔ Salted egg | 6 |
| Hor Heep ↔ Grandchild | 5 |
| Wrestling ↔ Golf | 4 |
| Aunt (Father's younger brother or sister) ↔ Or Aang | 4 |

- **Minimal pairs.** Kinship terms, vowel pairs (u/ee, ai/aii) and egg types differ in one small handshape, location or movement detail. They are the core of C's errors.
- **Possible label ambiguity.** Grandmother/Grandma and Grandpa/Grandfather may be signed almost the same way, as formal and informal names for the same person. If so, part of these errors cannot be fixed. Checking the videos would settle it.
- **Places are different.** 76% of places errors go to a sign in another topic. Places are long compound signs (median 69.5 frames, the longest topic), and mean+max pooling over time throws away the order of their parts.
- **Most predicted wrongly:** Grandma (14 times), Chicken egg (9), Aunt (Father's younger brother or sister) (8), ee (7), Tennis (7).
- 16 of 184 classes are below 50% accuracy over the 3 seeds, and 98 are always right. With 2–3 validation clips per class, per-class numbers are noisy. The full list is in the JSON.

## Keypoint quality and clip length

- **Hand detection does not explain the errors.**
  - The always-wrong clips have at least one hand detected in 98.4% of frames, against 98.5% for always-right clips.
  - The correlation between per-clip accuracy and the share of frames with a hand detected is 0.04.
  - Clips with a hand detected in fewer than 95% of frames do score lower (75.2% at 80–95% detection, 66.7% below 80%, against 82.2% otherwise). There are only 51 such clips, so this costs about 1 point overall.
- **Clip length is mixed up with topic.** The shortest quarter of clips (17–44 frames) scores 88.5% and the others 74–81%. But numbers and alphabet, the easiest topics, are also the shortest (median 41 and 49 frames), so this is not a length effect.

## Confidence

| | Value |
|---|---|
| Mean confidence (top-1 probability) | 0.55 |
| Mean confidence when right / wrong | 0.61 / 0.33 |
| Expected calibration error (10 bins) | 25.8 points |
| Errors with confidence above 0.5 | 17% |

- C is underconfident: accuracy (81%) is well above its mean confidence (0.55). Label smoothing 0.1 is the likely cause.
- Of the errors, the right answer is ranked 2nd in 41%, 3rd–5th in 36% and lower in 23%. This is why top-5 is 96%.
- Confidence separates right from wrong well, so the demo can hold back unsure predictions:

| Show only if confidence ≥ | Clips shown | Accuracy on them |
|---|---|---|
| 0.3 | 83.6% | 88.2% |
| 0.5 | 60.6% | 94.6% |
| 0.7 | 31.0% | 97.9% |

## Compared with A and CKD

| On C's… | Clips | A right | CKD right |
|---|---|---|---|
| always-wrong clips | 64 | 28.6% | 6.8% |
| seed-unstable clips (C: 52.7%) | 50 | 92.7% | 69.3% |
| always-right clips | 354 | 97.8% | 98.9% |

- A also always gets 38 of C's 64 always-wrong clips wrong. These are hard for any model on these keypoints.
- CKD's gain over C comes from the seed-unstable clips. Distillation made C more consistent; it did not teach C the hard pairs.
- If you could always pick whichever of C or A is right (seed-averaged), validation top-1 would be 89.3%. That upper bound is room for the A + C fusion, which hasn't been started.

## Signers

Per-signer accuracy (by filename prefix) ranges from 48% to 100%, but many prefixes have fewer than 15 validation clips. The official split is signer-disjoint per sign, and signer prefixes overlap across glosses. So signer and sign are mixed together here, and this is not evidence about unseen signers. Per-signer numbers are in the JSON.

## What would help

- **Finer hand detail** for the minimal pairs: hand-local coordinates (relative to the wrist) or finger-joint angles as extra features, and a bigger weight on the known confusable pairs in the loss.
- **Keeping temporal order** for long compound signs (places): attention pooling, or a small temporal transformer head in place of mean+max pooling.
- **A confidence threshold in the demo** (about 0.5), showing the top 3 when below it.
- **Fusing A + C**, given the 89.3% upper bound above.
- **Not:** more epochs or more seeds. The hard core is the same across seeds, and C's always-right clips are already 98–99% right for A and CKD.
