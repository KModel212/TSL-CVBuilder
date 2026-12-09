# Agent instructions

Read [README.md](README.md) first for the project overview, data rules, official split, workflow, and pipeline ownership.

Before working on scoring or evaluation, read [docs/scoring.md](docs/scoring.md) for the current scoring rules, CLI usage, final-report requirements, automatic results logging, and validation provenance locking. The original team proposal is [docs/proposal.docx](docs/proposal.docx); the Markdown guides record later agreed clarifications and current implementation status. See [docs/data_check.md](docs/data_check.md) for known data issues and split confirmation.

Key rules (details in README.md and docs/scoring.md):
- Confirmed GitHub owners: Pipeline A = @NoHaxJustTuL (Member 1), Pipeline B = @KModel212 (Member 2; Pipeline B was cancelled on 2026-12-09, so do not extend it), Pipeline C = @Denchanon (Member 3). Use usernames without `@` in scoring artifact owner tokens.
- Never upload or publish the TSL-ONE-S videos or signer frames (Section 2). `TSL-ONE-S/` stays git-ignored.
- Use the shared manifest `data/manifests/evaluation-confirmed.json` for split membership, class indices, and clip order (3,327 train / 468 val / 357 test). All pipelines must use the same manifest.
- `data/tsl_one_s_dataset.json` is the source metadata used to generate that manifest with `python -m tsl.metrics prepare`. Preserve its confirmed official signer-independent assignments; do not create a separate split or edit the manifest by hand. See `docs/scoring.md` for preparation and sharing instructions.
- Tune on validation only; run test inference once per final model per seed and disclose additional inference runs (Section 3.4). Re-scoring saved logits is not new inference.
- Test scoring always requires a complete final report: matching validation report, benchmark, and applicable preprocessing times or explicit N/A reasons. Follow `docs/scoring.md`.
- The official split is signer-disjoint per sign; signer prefixes overlap across glosses. Do not claim globally unseen signers. `Clip.signer` exposes the upstream filename-prefix convention, not a new split rule.
- Training, extraction and the web demo must share `src/tsl/mediapipe_holistic.py` and `tsl.keypoints.prepare()`; keep `tsl.data.classes()` in manifest order.
- No horizontal flips without swapping left/right hands.
- Successful scoring CLI commands log kept runs to `results/runs.csv` (Section 8). Python callers must use `save_result(...)` after `score(...)` to persist and log the report. Do not manually append a duplicate row.
- Final test results lock the run to their saved validation report. A changed validation report or a test report referencing another validation is rejected. Re-logging the same saved validation preserves final scores, date, latency, and hardware; see `docs/scoring.md`.
- Scoring accepts explicit paths; it does not load `.env` or expand `TSL_DATA_ROOT`. The shared config loader reads `.env` for data paths and loads pipeline YAML with `key=value` overrides. Shared training helpers (`tsl.training`), Pipeline A (ST-GCN: train, ensemble, evaluate) and Pipeline C (light keypoint model, ONNX export) are implemented and have final 3-seed test results. Pipeline B (RGB) is cancelled; its code and README stay as a record. Crop/trim and native demo TODOs remain scaffolds. MediaPipe extraction and the web demo (C or CKD, picked in the page) are implemented. Distilling A into C is done (`fusion/`, pipeline token `CKD`, owner `NoHaxJustTuL`, final 3-seed test results); fusing A + C is not started.
