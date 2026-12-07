"""keypoints.prepare / resample / motion / hflip on synthetic clips (no signer data)."""

import json

import numpy as np
import pytest

from tsl import keypoints as kp
from tsl import mediapipe_holistic as mph

W, H = 400, 600


def synthetic(t=12, seed=0):
    """(T, 553, 4) cache-like clip: everything detected, shoulders at known spots."""
    rng = np.random.default_rng(seed)
    raw = np.zeros((t, mph.N_POINTS, 4), np.float32)
    raw[..., :3] = rng.uniform(0.2, 0.8, (t, mph.N_POINTS, 3))
    raw[..., 3] = 1.0
    raw[:, 11, :2] = (0.60, 0.40)  # signer's left shoulder (image right)
    raw[:, 12, :2] = (0.40, 0.40)
    raw[:, mph.POSE, 3] = 0.9
    return raw


def test_joint_sets():
    assert kp.JOINT_SETS["upper68"].size == 68
    assert np.array_equal(kp.JOINT_SETS["mp75"], np.arange(75))
    for name, perm in kp.MIRROR.items():
        assert np.array_equal(perm[perm], np.arange(perm.size)), name


@pytest.mark.parametrize("joints", ["mp75", "upper68"])
def test_prepare_centers_and_scales_on_shoulders(joints):
    x = kp.prepare(synthetic(), W, H, joints)
    idx = kp.JOINT_SETS[joints]
    ls, rs = (int(np.flatnonzero(idx == s)[0]) for s in (11, 12))
    assert x.shape == (12, idx.size, 4) and x.dtype == np.float32
    np.testing.assert_allclose(x[:, ls, :2], [[0.5, 0.0]] * 12, atol=1e-6)
    np.testing.assert_allclose(x[:, rs, :2], [[-0.5, 0.0]] * 12, atol=1e-6)


def test_aspect_is_corrected():
    raw = synthetic()
    j = 20  # pose point, kept in mp75
    raw[:, j, :2] = (0.5 + 0.1, 0.4 + 0.1)  # 0.1 of width right, 0.1 of height down
    x = kp.prepare(raw, W, H, "mp75")
    shoulder_px = 0.2 * W
    np.testing.assert_allclose(x[0, j, :2], [0.1 * W / shoulder_px, 0.1 * H / shoulder_px],
                               rtol=1e-5)


def test_select_then_prepare_equals_prepare():
    raw = synthetic()
    a = kp.prepare(raw, W, H, "upper68")
    b = kp.prepare(kp.select(raw, "upper68"), W, H, "upper68")
    np.testing.assert_array_equal(a, b)


def test_short_interior_gap_filled_long_and_edge_gaps_not():
    raw = synthetic(t=30)
    lh = mph.LEFT_HAND
    raw[3:6, lh] = 0                      # interior, 3 frames: filled
    raw[10:21, lh] = 0                    # interior, 11 frames: too long
    raw[25:, lh] = 0                      # at the end: never filled
    x = kp.prepare(raw, W, H, "mp75")
    c = x[:, lh, 3]
    assert np.all(c[3:6] == kp.INTERP_CONF)
    assert np.all(c[10:21] == 0) and np.all(c[25:] == 0)
    assert np.all(x[10:21, lh, :3] == 0)
    mid = (x[2, lh, :3] + x[6, lh, :3]) / 2
    np.testing.assert_allclose(x[4, lh, :3], mid, atol=1e-5)


def test_missing_points_stay_exactly_zero():
    raw = synthetic()
    raw[:, mph.RIGHT_HAND] = 0
    x = kp.prepare(raw, W, H, "upper68")
    rh = np.isin(kp.JOINT_SETS["upper68"], np.arange(mph.RIGHT_HAND.start, mph.RIGHT_HAND.stop))
    assert not x[:, rh].any()


def test_shoulder_median_ignores_low_visibility_frames():
    raw = synthetic()
    raw[:3, 11, :2] = (0.9, 0.9)
    raw[:3, 11, 3] = 0.1                  # bad frames, visibility < 0.5
    x = kp.prepare(raw, W, H, "mp75")
    np.testing.assert_allclose(x[5, 11, :2], [0.5, 0.0], atol=1e-6)


def test_no_shoulders_falls_back_to_image_center():
    raw = synthetic()
    raw[:, [11, 12]] = 0
    x = kp.prepare(raw, W, H, "mp75")
    j = 20
    exp = ((raw[0, j, 0] * W - W / 2) / W, (raw[0, j, 1] * H - H / 2) / W)
    np.testing.assert_allclose(x[0, j, :2], exp, rtol=1e-5)


def test_resample():
    clip = np.arange(5, dtype=np.float32).reshape(5, 1, 1)
    np.testing.assert_allclose(kp.resample(clip, 9)[:, 0, 0], np.arange(0, 4.5, 0.5))
    assert kp.resample(clip[:1], 4).shape == (4, 1, 1)


def test_motion():
    x = kp.prepare(synthetic(), W, H, "mp75")
    x[4, 30, 3] = 0
    m = kp.motion(x)
    assert m.shape == x.shape[:2] + (3,) and not m[0].any()
    np.testing.assert_allclose(m[2], x[2, :, :3] - x[1, :, :3])
    assert not m[4, 30].any() and not m[5, 30].any()


@pytest.mark.parametrize("joints", ["mp75", "upper68"])
def test_hflip(joints):
    x = kp.prepare(synthetic(), W, H, joints)
    f = kp.hflip(x, joints)
    np.testing.assert_array_equal(kp.hflip(f, joints), x)
    idx = kp.JOINT_SETS[joints]
    lh0 = int(np.flatnonzero(idx == mph.LEFT_HAND.start)[0])
    rh0 = int(np.flatnonzero(idx == mph.RIGHT_HAND.start)[0])
    np.testing.assert_array_equal(f[:, lh0, 1:], x[:, rh0, 1:])
    np.testing.assert_array_equal(f[:, lh0, 0], -x[:, rh0, 0])
    ls = int(np.flatnonzero(idx == 11)[0])
    np.testing.assert_allclose(f[:, ls, :2], [[0.5, 0.0]] * len(x), atol=1e-6)


def test_load_split_keypoints(tmp_path, monkeypatch):
    from tsl import data

    val = data.load_split("val")[:3]
    meta = {}
    for i, c in enumerate(val):
        np.save(tmp_path / f"{c.video_id}.npy", synthetic(t=8 + i, seed=i))
        meta[c.video_id] = {"width": W, "height": H}
    (tmp_path / "manifest.json").write_text(json.dumps({"clips": meta}))
    clips, arrays = kp.load_split_keypoints("val", "upper68", kp_dir=tmp_path)
    assert [c.video_id for c in clips] == [c.video_id for c in val]
    assert [a.shape for a in arrays] == [(8, 68, 4), (9, 68, 4), (10, 68, 4)]
    np.testing.assert_array_equal(arrays[1], kp.prepare(synthetic(9, 1), W, H, "upper68"))
    monkeypatch.setenv("TSL_KEYPOINTS_DIR", str(tmp_path))
    clips2, _ = kp.load_split_keypoints("val", "mp75")
    assert clips2 == clips
