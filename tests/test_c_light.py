"""Pipeline C checks that need no real data (fake keypoints only).

Keypoint preparation itself (aspect, centring, gaps, flips) is tested in tests/test_keypoints.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from pipelines.c_light.dataset import AUGMENT_DEFAULTS, KeypointDataset, augment
from pipelines.c_light.features import clip_features, feature_dim, hand_columns, temporal_crop, to_features
from pipelines.c_light.make_fake_keypoints import fake_clip
from pipelines.c_light.model import DepthwiseTemporalConv, build_model
from tsl import data
from tsl import keypoints as tsl_kp

CFG = {"joints": "upper68", "frames": 32, "use_z": False, "motion": True, "conf_threshold": 0.5,
       "embed_dim": 32, "blocks": 2, "kernel": 5, "dropout": 0.1, "gru": {"hidden": 32, "layers": 2}}
NUM_CLASSES = 184
W, H = 420, 600  # portrait, like TSL-ONE-S


def _raw(label: int = 3, seed: int = 0, w: int = W, h: int = H) -> np.ndarray:
    """Fake (T, 553, 4) MediaPipe cache clip."""
    return fake_clip(label, np.random.default_rng(seed), w / h)


def _prepared(label: int = 3, seed: int = 0) -> np.ndarray:
    return tsl_kp.prepare(_raw(label, seed), W, H, CFG["joints"])


def test_feature_shape():
    x = clip_features(_prepared(), CFG)
    assert x.shape == (32, feature_dim(CFG)) == (32, 68 * 2 * 2 + 2)
    assert np.isfinite(x).all()
    # nobody in view: prepare() gives all zeros, features stay finite
    empty = clip_features(tsl_kp.prepare(np.zeros((5, 553, 4), np.float32), W, H, "upper68"), CFG)
    assert empty.shape == (32, feature_dim(CFG)) and np.isfinite(empty).all() and not empty.any()


def test_features_wrong_joint_count():
    with pytest.raises(ValueError, match="joints=upper68"):
        to_features(np.zeros((32, 75, 4), np.float32), CFG)


def test_hand_flags_and_low_confidence():
    clip = tsl_kp.resample(_prepared(), 32)
    left, right = hand_columns("upper68")
    assert len(left) == len(right) == 21
    clip[:, left, 3] = 0.0  # left hand never seen
    clip[:, :6, 3] = 0.2  # shoulders / elbows / wrists below conf_threshold
    x = to_features(clip, CFG)
    assert (x[:, -2] == 0).all()  # left hand flag
    assert x[:, :12].sum() == 0  # their x, y became zeros


def test_temporal_crop():
    clip = np.arange(100, dtype=np.float32)[:, None, None] * np.ones((1, 68, 4), np.float32)
    rng = np.random.default_rng(0)
    for _ in range(20):
        part = temporal_crop(clip, rng, (0.8, 1.0))
        assert 80 <= len(part) <= 100 and (np.diff(part[:, 0, 0]) == 1).all()


def test_demo_path_matches_training_eval_path():
    """web/app.py: prepare(window) -> resample(frames) -> predictor; training eval: prepare(clip) ->
    dataset resample -> features. Same raw clip, same features."""
    raw = _raw()
    demo_clip = tsl_kp.resample(tsl_kp.prepare(raw, W, H, CFG["joints"]), CFG["frames"])
    ds = KeypointDataset([tsl_kp.prepare(raw, W, H, CFG["joints"])], [3], CFG, train=False)
    np.testing.assert_array_equal(clip_features(demo_clip, CFG), ds[0][0].numpy())


def test_same_body_portrait_and_landscape():
    """The same signer seen in a portrait clip and a landscape webcam frame gives the same features."""
    raw = _raw()
    wide = raw.copy()  # same height, twice the width: x shrinks by half around the middle
    seen = wide[..., 3] > 0
    wide[..., 0] = np.where(seen, raw[..., 0] * 0.5 + 0.25, 0.0)
    wide[..., 2] = np.where(seen, raw[..., 2] * 0.5, 0.0)
    a = clip_features(tsl_kp.prepare(raw, W, H, "upper68"), CFG)
    b = clip_features(tsl_kp.prepare(wide, 2 * W, H, "upper68"), CFG)
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_augment_keeps_missing_points_zero():
    clip = tsl_kp.resample(_prepared(), 32)
    aug = {**AUGMENT_DEFAULTS, "hand_drop": 1.0, "hflip": 1.0}
    out = augment(clip, "upper68", aug, np.random.default_rng(0))
    left, right = hand_columns("upper68")
    assert not out[:, np.r_[left, right]].any()
    assert (out[out[..., 3] == 0] == 0).all()


def test_depthwise_matches_conv1d():
    dw = DepthwiseTemporalConv(8, 5)
    conv = nn.Conv1d(8, 8, 5, padding=2, groups=8, bias=False)
    conv.weight.data = dw.weight.data[:, None, :].clone()
    x = torch.randn(2, 11, 8)
    torch.testing.assert_close(dw(x), conv(x.transpose(1, 2)).transpose(1, 2))


@pytest.mark.parametrize("name", ["cnn1d", "gru"])
def test_models_forward(name):
    model = build_model({**CFG, "model": name}, feature_dim(CFG), NUM_CLASSES).eval()
    out = model(torch.randn(3, 32, feature_dim(CFG)))
    assert out.shape == (3, NUM_CLASSES)


def test_dataset_train_and_eval():
    arrays = [_prepared(i % 3, seed=i) for i in range(6)]
    labels = [i % 3 for i in range(6)]
    teacher = np.full((6, NUM_CLASSES), 1 / NUM_CLASSES, np.float32)
    train = KeypointDataset(arrays, labels, {**CFG, "augment": {"hflip": 0.5}}, train=True, teacher=teacher)
    x, y, i, t = train[2]
    assert x.shape == (32, feature_dim(CFG)) and y == labels[2] and i == 2 and t.shape == (NUM_CLASSES,)
    ev = KeypointDataset(arrays, labels, CFG, train=False)
    torch.testing.assert_close(ev[1][0], ev[1][0])  # deterministic without augmentation


def _checkpoint(tmp_path, name="cnn1d"):
    from pipelines.c_light.features import feature_cfg

    labels = list(data.classes())
    cfg = {**CFG, "model": name}
    model = build_model(cfg, feature_dim(cfg), len(labels)).eval()
    state = {"cfg": cfg, "features": feature_cfg(cfg), "in_dim": feature_dim(cfg), "labels": labels,
             "model": model.state_dict()}
    path = tmp_path / f"{name}.pt"
    torch.save(state, path)
    return path, labels


def _demo_clip(frames: int = 32) -> np.ndarray:
    return tsl_kp.resample(tsl_kp.prepare(_raw()[:40], 640, 480, "upper68"), frames)


def test_predictor_torch(tmp_path):
    from pipelines.c_light.predictor import CLightPredictor

    path, labels = _checkpoint(tmp_path)
    pred = CLightPredictor(labels, str(path))
    top = pred.predict(_demo_clip(), top_k=5)
    probs = [p for _, p in top]
    assert len(top) == 5 and probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1 + 1e-6
    assert pred.predict(_demo_clip(16), 5) is not None  # other frame counts are resampled
    with pytest.raises(ValueError, match="joints: upper68"):
        pred.predict(tsl_kp.resample(tsl_kp.prepare(_raw()[:40], 640, 480, "mp75"), 32), 5)


@pytest.mark.parametrize("name", ["cnn1d", "gru"])
def test_onnx_matches_torch(tmp_path, name):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from pipelines.c_light.export_onnx import export, load_checkpoint
    from pipelines.c_light.predictor import CLightPredictor

    path, labels = _checkpoint(tmp_path, name)
    model, state = load_checkpoint(path)
    out = tmp_path / f"{name}.onnx"
    export(model, state, out)
    import onnxruntime as ort

    batch = np.random.default_rng(0).normal(size=(3, 32, feature_dim(CFG))).astype(np.float32)
    got = ort.InferenceSession(str(out)).run(None, {"x": batch})[0]  # batch size is not fixed
    with torch.no_grad():
        np.testing.assert_allclose(got, model(torch.from_numpy(batch)).numpy(), atol=1e-4)
    clip = _demo_clip()
    a = CLightPredictor(labels, str(path)).predict(clip, 5)
    b = CLightPredictor(labels, str(out)).predict(clip, 5)
    assert [g for g, _ in a] == [g for g, _ in b]
    np.testing.assert_allclose([p for _, p in a], [p for _, p in b], atol=1e-4)


def test_sweep_measure_and_csv(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    import csv

    from pipelines.c_light import sweep

    path, _ = _checkpoint(tmp_path)
    state = torch.load(path, weights_only=False)
    state.update(val_top1=0.5, epoch=9)
    best = tmp_path / "c_sweep_tiny" / "best.pt"
    best.parent.mkdir()
    torch.save(state, best)
    base = {**CFG, "model": "cnn1d", "embed_dim": 192, "run_name": "x", "seed": 0}
    row = sweep.measure(best, lambda joints: [_prepared(seed=i) for i in range(3)], base, "test cpu")
    assert row["run"] == "c_sweep_tiny" and row["changed"] == "embed_dim=32"
    assert row["val_top1_pct"] == 50.0 and row["best_epoch"] == 10 and row["params"] > 0
    assert row["onnx_ms"] > 0 and row["torch_ms"] > 0 and best.with_suffix(".onnx").exists()
    out = tmp_path / "results.csv"
    sweep.write_csv([row, {**row, "run": "c_sweep_tiny_s1", "seed": 1}], out)
    with open(out, newline="") as f:
        assert next(csv.reader(f)) == sweep.FIELDS
    table = sweep.markdown([row, {**row, "run": "c_sweep_tiny_s1", "seed": 1}])
    assert "| c_sweep_tiny | 2 | 50.00 (50.00-50.00)" in table


def test_sweep_expand_seeds():
    from pipelines.c_light import sweep

    runs = sweep.expand(sweep.GRID, ["c_sweep_b2"], [1, 2])
    assert runs == [("c_sweep_b2_s1", ["frames=32", "blocks=2", "run_name=c_sweep_b2_s1", "seed=1"]),
                    ("c_sweep_b2_s2", ["frames=32", "blocks=2", "run_name=c_sweep_b2_s2", "seed=2"])]
    with pytest.raises(SystemExit, match="not in GRID"):
        sweep.expand(sweep.GRID, ["nope"], None)


def test_error_analysis_counts_pairs_and_stability():
    from pipelines.c_light.error_analysis import analyse

    # 4 clips, 3 classes; class 0 and 1 in topic 08, class 2 in topic 25
    y = np.array([0, 1, 2, 2])
    eye = np.eye(3) * 0.8 + 0.1  # row k: confident in class k
    seed_a = eye[[0, 0, 2, 2]]        # clip 1 wrong (1 -> 0)
    seed_b = eye[[0, 0, 2, 1]]        # clip 1 wrong again, clip 3 wrong (2 -> 1)
    r = analyse([seed_a, seed_b], y, ["x", "y", "z"], np.array(["08", "08", "25", "25"]),
                np.array(["01", "02", "01", "02"]), ["01_08_0001", "02_08_0002", "01_25_0003", "02_25_0003"],
                compare={"A": [eye[[0, 1, 2, 2]]]})
    assert r["clips_by_seeds_correct"] == {"0": 1, "1": 1, "2": 2}
    assert r["errors"] == 3
    assert r["top_pairs"][0] == {"a": "x", "b": "y", "errors": 2}
    assert r["errors_within_topic_by_topic"]["family"] == {"errors": 2, "within_pct": 100.0}
    assert r["errors_within_topic_by_topic"]["sports"] == {"errors": 1, "within_pct": 0.0}
    assert [c["video_id"] for c in r["always_wrong_clips"]] == ["02_08_0002"]
    assert r["A_on_C"]["always_wrong_acc"] == 100.0
