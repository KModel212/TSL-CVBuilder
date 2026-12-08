"""Pipeline A (ST-GCN): graph, stream features, augmentation, model, training, ensemble.
Synthetic clips only (no signer data)."""

import json

import numpy as np
import pytest
import torch

from pipelines.a_stgcn import dataset as ds
from pipelines.a_stgcn import ensemble, graph
from pipelines.a_stgcn.model import build_model
from tsl import keypoints as kp
from tsl.data import Clip

JOINTS = ("upper68", "mp75")


def prepared(t=20, joints="upper68", seed=0, missing=True):
    """A prepared-looking (T, J, 4) clip with some missing points."""
    rng = np.random.default_rng(seed)
    j = kp.JOINT_SETS[joints].size
    x = np.zeros((t, j, 4), np.float32)
    x[..., :3] = rng.normal(0, 1, (t, j, 3))
    x[..., 3] = 1.0
    if missing:
        x[3:7, 10:20] = 0  # part of a hand gone for a few frames
        x[:, -1] = 0  # one point never detected
    return x


def small_cfg(**kw):
    cfg = {"joints": "upper68", "frames": 16, "channels": [8, 16], "temporal_kernel": 3,
           "dropout": 0.0, "batch_size": 4, "epochs": 1, "run_name": "t",
           "optimizer": {"name": "adamw", "lr": 1e-2, "weight_decay": 0.0},
           "label_smoothing": 0.0, "mixup_prob": 0.0, "mixup_alpha": 0.2,
           "augment": {}, "num_workers": 0, "device": "cpu"}
    return {**cfg, **kw}


# --- graph ---


@pytest.mark.parametrize("joints", JOINTS)
def test_graph_is_connected_tree_and_mirror_symmetric(joints):
    g = graph.build(joints)
    n = kp.JOINT_SETS[joints].size
    assert g.num_nodes == n and g.A.shape == (3, n, n)
    assert (g.hops >= 0).all() and g.parents[g.root] == g.root
    for j in range(n):  # every parent is one hop closer to the root
        if j != g.root:
            assert g.hops[g.parents[j]] == g.hops[j] - 1
    m = kp.MIRROR[joints]
    assert {tuple(sorted((m[a], m[b]))) for a, b in g.edges} == set(g.edges)
    assert (m[g.parents] == g.parents[m]).all()
    assert np.allclose(g.A.sum(axis=(0, 2)), 1)


def test_wrists_join_the_hand_of_the_same_side():
    g = graph.build("upper68")
    idx = list(kp.JOINT_SETS["upper68"])
    lh_wrist = idx.index(33)  # LEFT_HAND.start
    assert idx[g.parents[lh_wrist]] == 15  # pose left wrist (signer's left)


# --- features and augmentation ---


@pytest.mark.parametrize("stream", ds.STREAMS)
def test_features_shape_and_missing_zero(stream):
    clip = prepared()
    x = ds.features(clip, "upper68", stream)
    assert x.shape == (4, 20, 68) and x.dtype == np.float32
    assert np.isfinite(x).all()
    assert (x[:, :, -1] == 0).all()  # never-detected point
    assert (x[:, 3:7, 10:20] == 0).all()


def test_bone_and_motion_values():
    clip = prepared(missing=False)
    g = graph.build("upper68")
    bone = ds.features(clip, "upper68", "bone")
    j = 7
    assert np.allclose(bone[:3, :, j].T, clip[:, j, :3] - clip[:, g.parents[j], :3])
    assert (bone[:3, :, g.root] == 0).all()
    mo = ds.features(clip, "upper68", "joint_motion")
    assert (mo[:3, 0] == 0).all()
    assert np.allclose(mo[:3, 1:].transpose(1, 2, 0), np.diff(clip[..., :3], axis=0), atol=1e-6)


def test_unknown_stream():
    with pytest.raises(ValueError):
        ds.features(prepared(), "upper68", "hands")


def test_augment_keeps_missing_zero_and_shape():
    rng = np.random.default_rng(0)
    clip = prepared(t=30)
    for _ in range(20):
        out = ds.augment(clip, "upper68", {"hand_dropout": 0.5, "hflip_prob": 0.5}, rng)
        assert 24 <= out.shape[0] <= 30 and out.shape[1:] == clip.shape[1:]
        missing = out[..., 3] == 0
        assert (out[missing] == 0).all()
        assert np.isfinite(out).all()


def test_augment_identity_when_disabled():
    off = {"temporal_crop": [1.0, 1.0], "rotate_deg": 0.0, "scale": [1.0, 1.0],
           "shear": 0.0, "hand_dropout": 0.0, "hflip_prob": 0.0}
    clip = prepared()
    assert np.allclose(ds.augment(clip, "upper68", off, np.random.default_rng(0)), clip)


# --- model, training, ensemble ---


@pytest.mark.parametrize("joints", JOINTS)
def test_model_forward(joints):
    cfg = small_cfg(joints=joints)
    model = build_model(cfg, 184).eval()
    x = torch.from_numpy(np.stack([ds.model_input(prepared(joints=joints), cfg, s)
                                   for s in ("joint", "bone")]))
    assert model(x).shape == (2, 184)


def test_train_learns_tiny_set_and_resumes(tmp_path):
    from pipelines.a_stgcn import train

    clips = [Clip(f"01_01_{i:04d}", i, f"g{i}", "01", 1) for i in range(4)]
    arrays = [prepared(seed=i, missing=False) for i in range(4)]
    cfg = small_cfg(epochs=40, augment={"temporal_crop": [1.0, 1.0], "rotate_deg": 0.0,
                                        "scale": [1.0, 1.0], "shear": 0.0,
                                        "hand_dropout": 0.0})
    sets = (ds.KeypointDataset(clips, arrays, cfg, "joint", True),
            ds.KeypointDataset(clips, arrays, cfg, "joint", False))
    run = train.train(cfg, "joint", 0, tmp_path / "run", datasets=sets)
    best = torch.load(run / "best.pt", weights_only=False)
    assert best["metric"] == 100.0
    assert json.loads((run / "val_video_ids.json").read_text()) == [c.video_id for c in clips]
    assert np.load(run / "val_logits.npy").shape == (4, 184)
    # Rerunning resumes after the last epoch instead of training again.
    log_lines = (run / "log.csv").read_text().count("\n")
    train.train(cfg, "joint", 0, run, datasets=sets)
    assert (run / "log.csv").read_text().count("\n") == log_lines
    # A changed config must not silently resume someone else's run.
    with pytest.raises(ValueError):
        train.train({**cfg, "frames": 8}, "joint", 0, run, datasets=sets)


def test_weight_grid_sums_to_one():
    grid = ensemble.weight_grid(4, 0.1)
    assert len(grid) == 286 and all(np.isclose(sum(w), 1) for w in grid)
    assert np.var(grid[0]) == min(np.var(w) for w in grid)
    with pytest.raises(ValueError):
        ensemble.weight_grid(2, 0.3)


def test_ensemble_search_prefers_the_better_stream():
    rng = np.random.default_rng(0)
    labels = np.arange(20) % 5
    good = np.eye(5)[labels] * 5 + rng.normal(0, 0.1, (20, 5))
    bad = np.eye(5)[(labels + 1) % 5] * 10  # confidently wrong
    weights, m = ensemble.search([bad, good], labels, 0.1)
    assert m["top1_pct"] == 100.0 and weights[1] > weights[0]
    combined = ensemble.combine([bad, good], weights)
    assert np.isfinite(combined).all()
    assert np.allclose(np.exp(combined).sum(axis=1), 1)
