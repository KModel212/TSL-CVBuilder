"""Signing detector for the web demo (synthetic keypoints)."""

import numpy as np
import pytest

from tsl import mediapipe_holistic as mph
from web import activity
from web.keypoints import L_SHOULDER, R_SHOULDER

W, H = 640, 480


def frame(wrist_y: float | None, shoulders: bool = True) -> np.ndarray:
    """Shoulders at y=0.4 (shoulder width 0.25 * W = 160 px); one right hand with its wrist
    at wrist_y (normalised), or no hand."""
    kp = np.zeros((mph.N_POINTS, 4), np.float32)
    if shoulders:
        kp[L_SHOULDER] = [0.625, 0.4, 0, 0.99]
        kp[R_SHOULDER] = [0.375, 0.4, 0, 0.99]
    if wrist_y is not None:
        kp[mph.RIGHT_HAND, :] = [0.4, wrist_y, 0, 1]
    return kp


# raise line: 0.4 * 480 + 0.5 * 160 = 272 px -> y = 0.567
UP, DOWN = 0.45, 0.75


@pytest.mark.parametrize(
    ("kp", "expected"),
    [
        (frame(UP), True),
        (frame(DOWN), False),
        (frame(None), False),
        (frame(UP, shoulders=False), None),
    ],
)
def test_hands_up(kp, expected):
    assert activity.hands_up(kp, W, H) is expected


def run(detector, ys, t0=0.0, fps=15):
    return [detector.update(frame(y), W, H, t0 + i / fps) for i, y in enumerate(ys)]


def test_starts_after_a_few_raised_frames_and_ends_after_a_pause():
    d = activity.SigningDetector()
    out = run(d, [DOWN] * 5 + [UP] * 20 + [DOWN] * 15)
    signing = [u.signing for u in out]
    first = signing.index(True)
    assert first == 5 + activity.START_FRAMES - 1 and out[first].started
    assert sum(u.started for u in out) == 1
    ends = [i for i, u in enumerate(out) if u.ended]
    assert len(ends) == 1
    gap = (ends[0] - 24) / 15  # seconds since the last raised frame
    assert activity.END_SECONDS - 1e-9 <= gap <= activity.END_SECONDS + 1 / 15 + 1e-9
    assert not any(signing[ends[0]:])


def test_short_drop_does_not_split_a_sign():
    d = activity.SigningDetector()
    out = run(d, [UP] * 10 + [None] * 4 + [UP] * 10)  # hand lost for ~0.27 s
    assert sum(u.started for u in out) == 1
    assert not any(u.ended for u in out)


def test_one_raised_frame_is_not_a_sign():
    d = activity.SigningDetector()
    assert not any(u.signing for u in run(d, [DOWN, UP, DOWN, UP, UP, DOWN]))


def test_no_body_is_reported():
    d = activity.SigningDetector()
    u = d.update(frame(UP, shoulders=False), W, H, 0.0)
    assert not u.body and not u.signing
