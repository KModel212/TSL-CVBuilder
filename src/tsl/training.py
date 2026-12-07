"""Planned shared training loop helpers (not implemented).

TODO:
- Save TSL_DATA_ROOT/checkpoints/<run>/last.pt every epoch (model, optimizer, scheduler, epoch, RNG).
- On start, auto-resume from last.pt if it exists (Colab/Kaggle sessions die).
- Keep best.pt chosen on VALIDATION only; never on test.
- Seed everything.
"""
