"""Keypoint loading and preparation, shared by training and the live demo.

NumPy only (no torch, no mediapipe). Training datasets and demo/webcam.py MUST both use
prepare(), so live input is prepared exactly like training input.

Input: the MediaPipe cache layout from tsl.mediapipe_holistic, (T, 553, 4)
[x, y, z, conf], or the same already narrowed to a joint set with select().

prepare(), in order:
1. select: keep a named joint set (JOINT_SETS), so (T, J, 4).
2. aspect: x *= width, y *= height, z *= width (pixel proportions, so portrait clips and
   a landscape webcam end up in the same space).
3. fill gaps: per part (pose, left hand, right hand, face), interior runs of up to
   MAX_GAP undetected frames between two detected frames are linearly interpolated,
   with conf = INTERP_CONF. Longer runs and runs at the start or end stay missing.
4. normalize: one center and scale per clip (per buffer in the demo): the median
   shoulder midpoint and median shoulder width over frames where both shoulders have
   visibility >= SHOULDER_VIS. x, y are centered; x, y, z are divided by the scale.
   Missing points (conf == 0) stay exactly 0.

Then pipelines build their own features (resample, motion, flatten, ...).
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from tsl import mediapipe_holistic as mph

MAX_GAP = 10  # frames, about 0.33 s at 30 fps
INTERP_CONF = 0.5
SHOULDER_VIS = 0.5
_POSE_L_SHOULDER, _POSE_R_SHOULDER = 11, 12

# --- joint sets (indices into the 553-point cache) and their left<->right mirrors ---

_POSE_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
               (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30),
               (31, 32)]
# MediaPipe face mesh: nose tip 1, chin 152, lips outer 0/17, inner 13/14 (centre line);
# eye corners 33/263, 133/362; eyebrows 70/300, 105/334, 107/336; lip corners 61/291;
# upper lip off-centre 37/267.
_FACE_CENTER = [1, 152, 0, 17, 13, 14]
_FACE_PAIRS = [(33, 263), (133, 362), (70, 300), (105, 334), (107, 336), (61, 291),
               (37, 267)]

_LH = list(range(mph.LEFT_HAND.start, mph.LEFT_HAND.stop))
_RH = list(range(mph.RIGHT_HAND.start, mph.RIGHT_HAND.stop))


def _face(i: int) -> int:
    return mph.FACE.start + i


_UPPER_FACE = _FACE_CENTER + [i for pair in _FACE_PAIRS for i in pair]

JOINT_SETS: dict[str, np.ndarray] = {
    # Pose 33 + both hands: cache points 0-74, the starter code's 75-point layout.
    "mp75": np.arange(mph.RIGHT_HAND.stop),
    # Shoulders, elbows, wrists + both hands + 20 face points.
    "upper68": np.array([11, 12, 13, 14, 15, 16] + _LH + _RH + [_face(i) for i in _UPPER_FACE]),
}

_MIRROR_PAIRS = (
    _POSE_PAIRS
    + list(zip(_LH, _RH))
    + [(_face(a), _face(b)) for a, b in _FACE_PAIRS]
)


def _mirror_perm(idx: np.ndarray) -> np.ndarray:
    """Permutation p over a joint set: column j's mirror image is column p[j]."""
    partner = {}
    for a, b in _MIRROR_PAIRS:
        partner[a], partner[b] = b, a
    pos = {int(c): j for j, c in enumerate(idx)}
    perm = []
    for c in idx:
        m = partner.get(int(c), int(c))
        if m not in pos:
            raise ValueError(f"joint {c} is in the set but its mirror {m} is not")
        perm.append(pos[m])
    return np.array(perm)


MIRROR: dict[str, np.ndarray] = {name: _mirror_perm(idx) for name, idx in JOINT_SETS.items()}


def _parts(idx: np.ndarray) -> dict[str, np.ndarray]:
    """Column positions of each MediaPipe part inside a joint set."""
    out = {}
    for name, sl in mph.PARTS.items():
        cols = np.flatnonzero((idx >= sl.start) & (idx < sl.stop))
        if cols.size:
            out[name] = cols
    return out


def _shoulder_cols(idx: np.ndarray) -> tuple[int, int]:
    cols = [np.flatnonzero(idx == s) for s in (_POSE_L_SHOULDER, _POSE_R_SHOULDER)]
    if any(c.size == 0 for c in cols):
        raise ValueError("joint set must contain both pose shoulders (11, 12)")
    return int(cols[0][0]), int(cols[1][0])


# --- preparation ---


def select(raw: np.ndarray, joints: str) -> np.ndarray:
    """(T, 553, 4) -> (T, J, 4). Passes through arrays already narrowed to `joints`."""
    idx = JOINT_SETS[joints]
    if raw.shape[1] == idx.size:
        return raw
    if raw.shape[1] != mph.N_POINTS:
        raise ValueError(f"expected {mph.N_POINTS} or {idx.size} points, got {raw.shape[1]}")
    return raw[:, idx]


def _fill_gaps(x: np.ndarray, cols: np.ndarray) -> None:
    """In place: interpolate interior missing runs of <= MAX_GAP frames for one part."""
    found = (x[:, cols, 3] > 0).any(axis=1)
    hits = np.flatnonzero(found)
    for a, b in pairwise(hits):
        gap = b - a - 1
        if 0 < gap <= MAX_GAP:
            w = (np.arange(1, gap + 1) / (gap + 1))[:, None, None]
            block = x[a, cols, :3] * (1 - w) + x[b, cols, :3] * w
            # a point missing at either end of the gap stays missing
            ok = (x[a, cols, 3] > 0) & (x[b, cols, 3] > 0)
            x[a + 1 : b, cols, :3] = np.where(ok[None, :, None], block, 0)
            x[a + 1 : b, cols, 3] = np.where(ok, INTERP_CONF, 0)[None, :]


def _center_scale(x: np.ndarray, idx: np.ndarray, width: int, height: int):
    ls, rs = _shoulder_cols(idx)
    conf = np.minimum(x[:, ls, 3], x[:, rs, 3])
    for good in (conf >= SHOULDER_VIS, conf > 0):
        if good.any():
            mid = (x[good, ls, :2] + x[good, rs, :2]) / 2
            dist = np.linalg.norm(x[good, ls, :2] - x[good, rs, :2], axis=1)
            scale = float(np.median(dist))
            if scale > 1e-6:
                return np.median(mid, axis=0), scale
    # No shoulders at all: centre of the image, 1 normalized image width as scale.
    return np.array([width / 2, height / 2]), float(width)


def prepare(raw: np.ndarray, width: int, height: int, joints: str) -> np.ndarray:
    """(T, 553 or J, 4) MediaPipe cache -> (T, J, 4) float32, prepared as described above."""
    idx = JOINT_SETS[joints]
    x = select(np.asarray(raw, dtype=np.float32), joints).copy()
    x[..., 0] *= width
    x[..., 1] *= height
    x[..., 2] *= width
    for cols in _parts(idx).values():
        _fill_gaps(x, cols)
    center, scale = _center_scale(x, idx, width, height)
    present = x[..., 3] > 0
    x[..., :2] -= center
    x[..., :3] /= scale
    x[~present, :3] = 0
    return x


# --- helpers for pipelines ---


def resample(clip: np.ndarray, n: int) -> np.ndarray:
    """(T, ...) -> (n, ...) by uniform linear interpolation over time."""
    t = clip.shape[0]
    if t == 1:
        return np.repeat(clip, n, axis=0)
    pos = np.linspace(0, t - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (pos - lo).reshape((-1,) + (1,) * (clip.ndim - 1))
    return (clip[lo] * (1 - w) + clip[hi] * w).astype(clip.dtype)


def motion(clip: np.ndarray) -> np.ndarray:
    """(T, J, 4) -> (T, J, 3) frame differences of x, y, z; first frame is 0.
    A difference involving a missing point (conf == 0) is 0."""
    out = np.zeros(clip.shape[:2] + (3,), dtype=clip.dtype)
    both = (clip[1:, :, 3] > 0) & (clip[:-1, :, 3] > 0)
    out[1:] = np.where(both[..., None], clip[1:, :, :3] - clip[:-1, :, :3], 0)
    return out


def hflip(clip: np.ndarray, joints: str) -> np.ndarray:
    """Mirror a PREPARED (T, J, 4) clip: negate x, swap left/right hands, pose and face
    pairs. A right-handed sign becomes the same sign made left-handed."""
    out = clip[:, MIRROR[joints]].copy()
    out[..., 0] *= -1
    return out + 0.0  # turn -0.0 into 0.0


# --- loading the cache ---


def load_manifest(kp_dir: Path | None = None) -> dict:
    from tsl import config

    kp_dir = Path(kp_dir) if kp_dir else config.keypoints_dir()
    return json.loads((kp_dir / "manifest.json").read_text())


def load_split_keypoints(
    split: str, joints: str, kp_dir: Path | None = None, prepared: bool = True
):
    """All clips of one split in memory, in tsl.data order.

    Returns (clips, arrays): list[tsl.data.Clip], and list of (T, J, 4) float32 arrays,
    prepared with prepare() unless prepared=False (then only selected).
    On Colab, copy keypoints/mediapipe/ to local disk first and point
    TSL_KEYPOINTS_DIR at it: reading thousands of small files from Drive is slow.
    """
    from tsl import config, data

    kp_dir = Path(kp_dir) if kp_dir else config.keypoints_dir()
    meta = load_manifest(kp_dir)["clips"]
    clips = data.load_split(split, available=set(meta))
    arrays = []
    for c in clips:
        raw = select(np.load(kp_dir / f"{c.video_id}.npy", mmap_mode="r"), joints)
        m = meta[c.video_id]
        arrays.append(prepare(raw, m["width"], m["height"], joints) if prepared
                      else np.array(raw, dtype=np.float32))
    return clips, arrays

