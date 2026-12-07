"""Pipeline C checks that need no real data (fake keypoints only)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from pipelines.c_light.dataset import KeypointDataset
from pipelines.c_light.features import (
    LEFT_HAND,
    RIGHT_HAND,
    clip_features,
    feature_dim,
    normalize,
    sample_indices,
)
from pipelines.c_light.make_fake_keypoints import fake_clip
from pipelines.c_light.model import build_model
from pipelines.c_light.split import EXPECTED, Clip, load_split

CFG = {"frames": 32, "points": "upper", "use_z": False, "motion": True, "conf_threshold": 0.5,
       "embed_dim": 32, "blocks": 2, "kernel": 5, "dropout": 0.1, "gru": {"hidden": 32, "layers": 2}}
NUM_CLASSES = 184


def _clip(label: int = 3, aspect: float = 0.7, seed: int = 0) -> np.ndarray:
    return fake_clip(label, np.random.default_rng(seed), aspect)


def test_split_sizes_and_signers():
    labels, splits = load_split()
    assert len(labels) == NUM_CLASSES
    assert {s: len(c) for s, c in splits.items()} == EXPECTED
    # per gloss, each (signer, gloss) pair is in one split only
    pairs = {s: {(c.signer, c.label) for c in clips} for s, clips in splits.items()}
    assert not (pairs["train"] & pairs["val"] or pairs["train"] & pairs["test"]
                or pairs["val"] & pairs["test"])


def test_normalize_ignores_shift_and_zoom():
    kp = _clip()
    moved = kp.copy()
    seen = moved[..., 3] > 0
    moved[..., :2] = np.where(seen[..., None], moved[..., :2] * 0.8 + 0.05, 0.0)
    moved[..., 2] = np.where(seen, moved[..., 2] * 0.8, 0.0)
    a, va = normalize(kp, aspect=0.7)
    b, vb = normalize(moved, aspect=0.7)
    assert (va == vb).all()
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_normalize_uses_aspect_ratio():
    """The same body in a portrait and a landscape frame gives the same features."""
    kp = _clip(aspect=0.6)
    seen = kp[..., 3] > 0
    # re-express the portrait (aspect 0.6) image in a wider frame (aspect 1.2) of the same height
    wide = kp.copy()
    wide[..., 0] = np.where(seen, kp[..., 0] * 0.5 + 0.25, 0.0)
    wide[..., 2] = np.where(seen, kp[..., 2] * 0.5, 0.0)
    a, _ = normalize(kp, aspect=0.6)
    b, _ = normalize(wide, aspect=1.2)
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_hands_stay_on_their_side():
    kp = _clip(label=0)
    pts, valid = normalize(kp, aspect=0.7)
    # the left shoulder (11) is the signer's left: positive x after normalisation
    assert pts[valid[:, 11], 11, 0].mean() > 0
    assert pts[valid[:, 12], 12, 0].mean() < 0
    # missing hand points stay exactly zero
    assert (pts[~valid] == 0).all()
    assert LEFT_HAND[0] == 33 and RIGHT_HAND[0] == 54


def test_sample_indices():
    assert list(sample_indices(32, 32)) == list(range(32))  # demo clips pass through unchanged
    idx = sample_indices(10, 32)
    assert len(idx) == 32 and idx.min() == 0 and idx.max() == 9
    idx = sample_indices(100, 32, np.random.default_rng(0))
    assert len(idx) == 32 and idx.max() - idx.min() >= 0.8 * 99 - 1


def test_feature_shape():
    x = clip_features(_clip(), CFG, aspect=0.7)
    assert x.shape == (32, feature_dim(CFG)) == (32, 67 * 2 * 2 + 2)
    assert np.isfinite(x).all()
    empty = clip_features(np.zeros((5, 75, 4), np.float32), CFG)  # nobody in view
    assert empty.shape == (32, feature_dim(CFG)) and np.isfinite(empty).all()


@pytest.mark.parametrize("name", ["cnn1d", "gru"])
def test_models_forward(name):
    model = build_model({**CFG, "model": name}, feature_dim(CFG), NUM_CLASSES).eval()
    out = model(torch.randn(3, 32, feature_dim(CFG)))
    assert out.shape == (3, NUM_CLASSES)


def _write_data(tmp_path, n=6):
    kdir = tmp_path / "keypoints" / "mediapipe"
    kdir.mkdir(parents=True)
    clips = [Clip(f"01_01_{i:04d}", i % 3) for i in range(n)]
    sizes = {}
    for i, c in enumerate(clips):
        np.save(kdir / f"{c.video_id}.npy", _clip(c.label, seed=i))
        sizes[c.video_id] = [400, 600]
    (kdir / "sizes.json").write_text(json.dumps(sizes))
    return kdir, clips


def test_dataset_train_and_eval(tmp_path):
    kdir, clips = _write_data(tmp_path)
    teacher = np.full((len(clips), NUM_CLASSES), 1 / NUM_CLASSES, np.float32)
    train = KeypointDataset(clips, kdir, CFG, train=True, teacher=teacher)
    x, y, i, t = train[2]
    assert x.shape == (32, feature_dim(CFG)) and y == clips[2].label and i == 2 and t.shape == (NUM_CLASSES,)
    ev = KeypointDataset(clips, kdir, CFG, train=False)
    torch.testing.assert_close(ev[1][0], ev[1][0])  # deterministic without augmentation


def _checkpoint(tmp_path, name="cnn1d"):
    labels, _ = load_split()
    cfg = {**CFG, "model": name}
    model = build_model(cfg, feature_dim(cfg), len(labels)).eval()
    state = {"cfg": cfg, "features": {k: cfg[k] for k in ("frames", "points", "use_z", "motion",
                                                          "conf_threshold")},
             "in_dim": feature_dim(cfg), "labels": labels, "model": model.state_dict()}
    path = tmp_path / f"{name}.pt"
    torch.save(state, path)
    return path, labels


def test_predictor_torch(tmp_path):
    from pipelines.c_light.predictor import CLightPredictor

    path, labels = _checkpoint(tmp_path)
    pred = CLightPredictor(labels, str(path))
    top = pred.predict(_clip()[:20], top_k=5, frame_size=(640, 480))
    probs = [p for _, p in top]
    assert len(top) == 5 and probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1 + 1e-6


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
    clip = _clip()[:40]
    a = CLightPredictor(labels, str(path)).predict(clip, 5, (640, 480))
    b = CLightPredictor(labels, str(out)).predict(clip, 5, (640, 480))
    assert [g for g, _ in a] == [g for g, _ in b]
    np.testing.assert_allclose([p for _, p in a], [p for _, p in b], atol=1e-4)
