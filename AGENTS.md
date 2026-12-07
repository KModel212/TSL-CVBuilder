# Agent instructions

Read [README.md](README.md) first: it is the team proposal and the source of truth for goals, data rules, the official split, scoring rules, and pipeline ownership.

Key rules (details in README.md):
- Never upload or publish the TSL-ONE-S videos or signer frames (Section 2). `TSL-ONE-S/` stays git-ignored.
- Use the official split from `tsl_one_s_dataset.json` (3,327 train / 468 val / 357 test) via `src/tsl/data.py`. It is signer-disjoint per sign only: signers overlap across glosses.
- Training and the live demo must use the same `src/tsl/mediapipe_holistic.py` and `src/tsl/keypoints.prepare()`.
- Tune on validation only; run the test set once per final model (Section 3.4).
- No horizontal flips without swapping left/right hands.
- Log kept runs in the results table (Section 8).
