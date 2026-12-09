"""Distillation helpers (fusion/): teacher softening, seed averaging, row order, sweep choice."""

from __future__ import annotations

import numpy as np
import pytest

from fusion.distill import (
    BASELINE_VAL,
    choose,
    parse_name,
    run_name,
    run_sets,
    summarize,
)
from fusion.distill_teacher import (
    average_probs,
    check_order,
    diagnostics,
    fill_rows,
    soften,
    softmax,
)
from pipelines.c_light.train import load_teacher
from tsl import data


def _probs(n=5, c=7, seed=0):
    return softmax(np.random.default_rng(seed).normal(size=(n, c)) * 3)


def test_soften_is_distribution_and_t1_is_identity():
    p = _probs()
    assert np.allclose(soften(p, 1.0), p)
    for t in (2.0, 4.0):
        q = soften(p, t)
        assert np.allclose(q.sum(1), 1)
        assert (q.argmax(1) == p.argmax(1)).all()
        assert (q.max(1) < p.max(1)).all()  # flatter
    with pytest.raises(ValueError):
        soften(p, 0)


def test_soften_matches_kd_target():
    """softmax(log p / T) equals softmax(logits / T) when p = softmax(logits)."""
    z = np.random.default_rng(1).normal(size=(4, 6))
    assert np.allclose(soften(softmax(z), 2.0), softmax(z / 2.0))


def test_average_probs_from_log_probs():
    a, b = _probs(seed=1), _probs(seed=2)
    avg = average_probs([np.log(a), np.log(b)])
    assert np.allclose(avg, (a + b) / 2)
    with pytest.raises(ValueError):
        average_probs([np.log(a), np.log(a[:3])])
    with pytest.raises(ValueError):
        average_probs([])


def test_check_order_and_fill_rows():
    expected = ["a", "b", "c", "d"]
    check_order(expected, expected)
    with pytest.raises(ValueError):
        check_order(["b", "a", "c", "d"], expected)
    vals = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    rows, missing = fill_rows(["a", "c", "d"], vals, expected)
    assert missing == ["b"]
    assert np.allclose(rows[[0, 2, 3]], vals)
    assert np.allclose(rows[1], 1 / 3)
    with pytest.raises(ValueError):
        fill_rows(["zz"], vals[:1], expected)


def test_diagnostics():
    p = np.array([[0.9, 0.1], [0.4, 0.6]])
    d = diagnostics(p, np.array([0, 0]))
    assert d["top1_pct"] == 50.0 and d["mean_max_prob"] == 0.75 and d["mean_true_prob"] == 0.65


def test_load_teacher_follows_train_clip_order(tmp_path):
    """Rows saved in load_split('train') order come back aligned to any clip subset/order."""
    order = [c.video_id for c in data.load_split("train")]
    teacher = np.zeros((len(order), 184), np.float32)
    teacher[np.arange(len(order)), np.arange(len(order)) % 184] = 1
    path = tmp_path / "teacher.npy"
    np.save(path, teacher)
    pick = [order[7], order[0], order[42]]
    rows = load_teacher({"distill": {"teacher": str(path)}}, pick)
    assert (rows.argmax(1) == np.array([7, 0, 42]) % 184).all()


def test_run_names_and_sets(tmp_path):
    name = run_name(0.7, 2.0, 1)
    assert name == "ckd_a70_t2_s1"
    assert parse_name(name) == (0.7, 2.0, 1)
    assert parse_name("c_light_v2") is None
    sets = run_sets(0.5, 4.0, 2, tmp_path)
    assert "pipeline=CKD" in sets and "owner=NoHaxJustTuL" in sets
    assert f"distill.teacher={tmp_path / 'teacher_T4.npy'}" in sets
    assert "distill.temperature=4.0" in sets and "seed=2" in sets


def test_choose_prefers_default_on_tie():
    def rows(a, t, vals):
        return [{"alpha": a, "temperature": t, "val_top1_pct": v} for v in vals]

    s = summarize(rows(0.7, 2.0, [83, 83, 83]) + rows(0.9, 2.0, [83.5, 83.5, 83.5]) + rows(0.5, 2.0, [84]))
    assert choose(s)["alpha"] == 0.7  # 0.9 is within 1 pt; 0.5 has only one seed
    s = summarize(rows(0.7, 2.0, [83] * 3) + rows(0.9, 2.0, [84.5] * 3))
    assert choose(s)["alpha"] == 0.9
    assert BASELINE_VAL == 81.84
