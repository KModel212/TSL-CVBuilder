# Pipeline C error analysis (test)

What the final `c_light_v2` runs get wrong on the test split, and whether the [validation analysis](ERROR_ANALYSIS.md) holds there. Results come from [error_analysis.py](error_analysis.py).

```bash
python -m pipelines.c_light.error_analysis --split test
# full results: TSL_DATA_ROOT/evaluation/c_error_analysis_test.json

# the same official runs on validation, for the comparison columns below
python -m pipelines.c_light.error_analysis --split val --runs c_light_v2 c_light_v2_s1 c_light_v2_s2 \
    --out $TSL_DATA_ROOT/evaluation/c_error_analysis_val_official.json
```

**No new test inference.** This reads the test logits the three final runs saved when they were scored (`results/runs.csv`, 2026-12-08). Re-reading saved logits is not a new inference run (README Section 3.4). The analysis was done after the models were final. Nothing in it was used to choose or change a model, and it must not be used to tune C.

## Summary

- **The kind of error carries over from validation to test. Which classes are hard mostly does not.**
  - Most errors are still near-identical signs: Thai vowels (i/u, ai/aii), kinship terms, and sports.
  - The per-class accuracy on validation and test has a correlation of only 0.25. Only 30% of test errors are between pairs C also confused on validation.
  - With 1–2 test clips per class, *which* classes fail depends a lot on the signer in that clip.
- **New on test: numbers are confused with fingerspelled letters.** Numbers drop from 94.9% (val) to 78.8% (test). 17 errors go between numbers and letters, such as Six → Bor Bai Mai, Nine → For Fun, and Dor Dek → One.
- **12.3% of test clips (44 of 357) are wrong on all 3 seeds**, close to validation (13.7%).
- **Confidence is the most stable finding.** Showing a prediction only at confidence ≥ 0.5 keeps 65% of test clips at 94.0% accuracy. On validation it kept 61% at 94.8%. The demo threshold chosen on validation holds on test.
- **Keypoint quality still does not explain the errors.** Clip length does not either. The length pattern on test is the opposite of validation's, which confirms it reflects the topic, not length.

## Setup

- **Models:** the official final C runs, `c_light_v2` seeds 0, 1 and 2 (`configs/c_light.yaml`: cnn1d, 48 frames, upper68).
  - Test top-1: 84.31 / 83.47 / 82.63 (mean 83.47). These match `results/runs.csv` exactly, which confirms the logits are aligned to the manifest.
  - Test top-5: 96.36 / 95.52 / 96.08.
- **Validation comparison** uses the same three official runs, not the retrained `c_diag` stand-ins of [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md). Their val top-1 is 83.12 / 81.84 / 80.56. So the val numbers here differ slightly from that file.
- **No A or CKD comparison.** Their test logits are not on this machine, and making them would be new test inference. If their saved test logits are copied into `TSL_DATA_ROOT/logits/`, the same command adds the comparison automatically.
- **Counting:** errors are counted over all 3 seeds (177 in total), so one clip can count up to 3 times. The test split has 357 clips: 173 classes have 2 clips and 11 have 1. One clip is 0.28 points.

## Stability across seeds

| Seeds correct (of 3) | Test clips | Val clips (same runs) |
|---|---|---|
| 3 | 281 | 361 |
| 2 | 19 | 23 |
| 1 | 13 | 20 |
| 0 | 44 | 64 |

- On the 32 seed-unstable test clips, C is right 53.1% of the time (val: 51.2%).
- Averaging the 3 seeds' probabilities gives 84.31 on test. That is the same as the best single seed and 0.8 points above the seed mean. On validation the gain was 0.6 points.

## By topic

The topic is the middle part of the video ID. The topic names are ours. Accuracy is the mean over 3 seeds.

| Topic | Test clips | Classes | Test C | Val C (same runs) | Test errors within topic |
|---|---|---|---|---|---|
| food | 24 | 12 | 93.1 | 85.2 | 60% (of 5) |
| countries | 24 | 12 | 88.9 | 79.2 | 63% (of 8) |
| alphabet | 98 | 49 | 86.1 | 87.5 | 63% |
| places | 65 | 37 | 85.1 | 78.4 | 45% |
| gender | 16 | 9 | 83.3 | 87.0 | 38% (of 8) |
| sports | 52 | 26 | 83.3 | 74.4 | 58% |
| numbers | 22 | 11 | 78.8 | 94.9 | 21% (of 14) |
| family | 56 | 28 | 72.6 | 72.6 | 63% |

- **Family is the weakest topic on both splits** (72.6% on each). It is the one topic-level result that is fully stable.
- **Places and sports are better on test** (+6.7 and +8.9 points). Small topics such as food, countries and gender move by 4 to 10 points between splits. With 16–24 clips, that is 1 to 2 clips per seed.
- **Numbers fall by 16 points.** 11 of their 14 errors go to another topic, mostly to fingerspelled letters (next section).

## Confusions

55% of test errors go to a sign in the same topic (val: 62%). Errors are spread over 85 different pairs, and the 20 most common pairs make up 46% of them.

| Pair | Test errors (3 seeds) | Val errors (same runs) |
|---|---|---|
| i ↔ u | 9 | 0 |
| Grandmother ↔ Grandma | 8 | 12 |
| Great-grandmother ↔ Great-grandfather | 6 | 7 |
| aii ↔ ai | 6 | 7 |
| Dor Dek ↔ One | 4 | 0 |
| Dor Dek ↔ Dor Cha-Daa | 4 | 3 |
| Future Park Rangsit ↔ For Fun | 4 | 0 |
| Relative ↔ Yor Ying | 4 | 0 |
| Amporn Gardens ↔ Wongwian Yai | 3 | 0 |
| Golf ↔ Tennis | 3 | 0 |
| For Fun ↔ Nine | 3 | 0 |
| Myanmar ↔ Thailand | 3 | 0 |

8 of the 12 most common test pairs never occur on validation.

- **The same minimal pairs recur.** Grandmother/Grandma, Great-grandmother/Great-grandfather and ai/aii are top pairs on both splits. The Thai vowels move around: u ↔ ee on validation, i ↔ u on test. These signs differ in one small handshape, location or movement detail.
- **Grandmother ↔ Grandma is again a top pair.** This supports the validation note that the two labels may be signed almost the same way. Checking the videos would settle it.
- **Numbers ↔ letters is new.** 17 errors go between numbers and the alphabet: 9 from numbers to letters and 8 from letters to numbers. Examples are Six → Bor Bai Mai (3), Nine → For Fun (3), Six → Wor Whaen (2) and Dor Dek → One (4 errors over the pair). Fingerspelled letters and number signs are both static one-hand handshapes, so a model that pools over time sees mostly the handshape. On validation this did not happen: all 5 numbers errors stayed within numbers.
- **Some validation pairs did not recur.** Aunt ↔ Uncle has 14 errors on validation and 2 on test. Chicken egg ↔ Duck egg / Salted egg has 11 on validation and 3 on test. With 2 test clips per class, one signer who signs a pair clearly removes the pair.
- **Most predicted wrongly:** One, For Fun, Aunt (Father's younger brother or sister) and Tomboy (7 times each), then i (6).
- 14 of 184 classes are below 50% accuracy over the 3 seeds, and 121 are always right. Only 4 classes are below 50% on both splits: u, Dor Cha-Daa, Grandmother and Great-grandmother. These are the most reliable "hard classes" for C.

## Keypoint quality and clip length

- **Hand detection does not explain the errors.**
  - Always-wrong test clips have a hand detected in 98.0% of frames, against 98.2% for always-right clips.
  - The correlation between per-clip accuracy and the share of frames with a hand detected is 0.02.
  - Unlike validation, clips with weaker detection do not score lower on test: 80.0% at 50–80% detection (10 clips) and 83.8% at 80–95% (33 clips), against 83.5% otherwise.
- **The length pattern flips.**

| Clip length quarter | Test frames | Test acc | Val frames | Val acc |
|---|---|---|---|---|
| shortest | 19–44 | 78.4 | 17–44 | 87.4 |
| 2nd | 45–53 | 81.2 | 45–53 | 74.6 |
| 3rd | 54–65 | 86.4 | 54–66 | 83.2 |
| longest | 66–194 | 87.5 | 67–152 | 81.9 |

On test the shortest clips are the weakest. Numbers (median 43.5 frames) are the shortest topic and dropped on test. On validation the shortest clips were the best, because numbers did well there. Length follows the topic, not the other way round.

## Confidence

| | Test | Val (same runs) |
|---|---|---|
| Mean confidence (top-1 probability) | 0.58 | 0.56 |
| Mean confidence when right / wrong | 0.62 / 0.37 | 0.61 / 0.33 |
| Expected calibration error (10 bins) | 25.9 points | 26.2 points |

- C stays underconfident on test: accuracy (83.5%) is well above its mean confidence (0.58). Label smoothing 0.1 is the likely cause.
- Of the errors, the right answer is ranked 2nd in 53%, 3rd–5th in 23% and lower in 24%. On validation, 2nd was 42%.

| Show only if confidence ≥ | Test: clips shown | Test: accuracy | Val: clips shown | Val: accuracy |
|---|---|---|---|---|
| 0.3 | 87.4% | 88.4% | 83.3% | 88.5% |
| 0.5 | 65.2% | 94.0% | 61.4% | 94.8% |
| 0.7 | 32.6% | 98.0% | 31.6% | 97.5% |

A threshold picked on validation would behave almost the same on test. This makes it the safest change to the live demo.

## Signers

Per-signer accuracy (by filename prefix) ranges from 28% to 100% on test, but 18 of 28 prefixes have fewer than 15 test clips. The official split is signer-disjoint per sign, and signer prefixes overlap across glosses. So signer and sign are mixed together here, and this is not evidence about unseen signers. Per-signer numbers are in the JSON.

## What this changes

- **The validation recommendations stand.**
  - Finer hand detail for minimal pairs (hand-local coordinates, finger-joint angles).
  - A confidence threshold of about 0.5 in the demo, showing the top 3 when below it.
  - Fusing A + C.
- **Add numbers vs fingerspelled letters to the list of confusable groups.** Finer handshape features should help these too. If a future model up-weights known confusable pairs, it must take them from validation and the training data, not from this test analysis.
- **Don't read per-class test results as fixed facts.** Per-class accuracy barely carries over between splits (correlation 0.25). Treat the four classes that are hard on both splits as the robust list: u, Dor Cha-Daa, Grandmother and Great-grandmother.
- **Report:** the test errors back up the validation story (minimal pairs, underconfidence, not keypoint quality). For the report, describe them as post-hoc, with no effect on model choice.
