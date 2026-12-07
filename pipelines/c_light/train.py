"""Pipeline C: light real-time keypoint model: planned training entry point (not implemented).

Owner: Denchanon (Member 3).

TODO:
- Parse --config and build the dataset/model with the shared training helpers.
- Use data/manifests/evaluation-confirmed.json via tsl.data.load_manifest.
- Choose checkpoints/settings on validation; run test inference once per final model per seed.
- Export val/test logits with tsl.logits.export_logits.
- Compute reports with tsl.metrics.score and persist/log them with tsl.results.save_result.
- Follow docs/scoring.md for final measurements and validation provenance locking.
"""
