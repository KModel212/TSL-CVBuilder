"""Pipeline B: RGB video model: training entry point.

TODO:
- Parse --config, build dataset/model, train with tsl.training (auto-resume).
- Evaluate on val; run test ONCE for final models.
- Save logits with tsl.logits, append a row with tsl.results.
"""
