"""Keypoint I/O and normalization (MediaPipe Holistic, with per-point confidence).

TODO:
- Load cached .npy per clip from TSL_DATA_ROOT/keypoints/mediapipe/.
- Normalize: center on shoulders, scale by shoulder width.
- Handle low-confidence hand points (zero out / interpolate).
- Never flip left/right without swapping hands.
"""
