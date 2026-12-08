"""Is the user signing yet? Gate live predictions on raised hands.

A frame counts as "hands up" when a MediaPipe hand is found and its wrist is above a line
RAISE_LINE shoulder widths below the shoulders. Measured on 400 TSL-ONE-S train clips
(highest detected wrist, in shoulder widths below the shoulder line): mid-sign median -0.02,
90th percentile 0.37; rest pose at the start/end of a clip median 0.46 / 0.67.

Signing starts after START_FRAMES hands-up frames in a row and ends once no hand has been up
for END_SECONDS, so short drops (a hand passing in front of the face, a missed detection)
don't split one sign. The rolling window still holds the rest frames before the sign, like
the untrimmed training clips do.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tsl import mediapipe_holistic as mph

from .keypoints import L_SHOULDER, R_SHOULDER

RAISE_LINE = 0.5  # shoulder widths below the shoulder line
START_FRAMES = 3  # about 0.2 s at 15 fps
END_SECONDS = 0.6
MIN_CONF = 0.5  # shoulder confidence, as kp.detected()
WRIST = 0  # index of the wrist in a MediaPipe hand


def hands_up(kp: np.ndarray, width: int, height: int) -> bool | None:
    """True if a hand is raised in one frame of (553, 4) keypoints; None if the shoulders
    aren't visible (no reference line)."""
    shoulders = kp[[L_SHOULDER, R_SHOULDER]]
    if (shoulders[:, 3] < MIN_CONF).any():
        return None
    sw = abs(float(shoulders[0, 0] - shoulders[1, 0])) * width
    if sw < 1:
        return None
    line = float(shoulders[:, 1].mean()) * height + RAISE_LINE * sw
    for part in (mph.LEFT_HAND, mph.RIGHT_HAND):
        wrist = kp[part][WRIST]
        if wrist[3] > 0 and wrist[1] * height < line:
            return True
    return False


@dataclass
class Update:
    signing: bool  # currently signing
    started: bool  # signing began on this frame
    ended: bool  # signing stopped on this frame
    body: bool  # shoulders visible


class SigningDetector:
    def __init__(
        self,
        start_frames: int = START_FRAMES,
        end_seconds: float = END_SECONDS,
    ) -> None:
        self.start_frames = start_frames
        self.end_seconds = end_seconds
        self.reset()

    def reset(self) -> None:
        self.signing = False
        self._up_run = 0
        self._last_up: float | None = None

    def update(self, kp: np.ndarray, width: int, height: int, t: float) -> Update:
        """Feed one frame (keypoints and its time in seconds)."""
        up = hands_up(kp, width, height)
        if up:
            self._up_run += 1
            self._last_up = t
        else:
            self._up_run = 0

        started = ended = False
        if not self.signing and self._up_run >= self.start_frames:
            self.signing = started = True
        elif self.signing and (self._last_up is None or t - self._last_up > self.end_seconds):
            self.signing = False
            ended = True
        return Update(self.signing, started, ended, up is not None)
