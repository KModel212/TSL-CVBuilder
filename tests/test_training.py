"""tsl.config.load_config overrides and tsl.training checkpoints / resume."""

import numpy as np
import pytest
import torch

from tsl import config, training


def test_parse_override_types():
    assert config.parse_override("lr=3e-4") == (["lr"], 3e-4)
    assert config.parse_override("streams=[bone, joint]") == (["streams"], ["bone", "joint"])
    assert config.parse_override("optimizer.lr=1.0e-3") == (["optimizer", "lr"], 1e-3)
    assert config.parse_override("run_name=a1e") == (["run_name"], "a1e")
    assert config.parse_override("device=null") == (["device"], None)
    with pytest.raises(ValueError):
        config.parse_override("epochs")


def test_load_config_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("epochs: 80\noptimizer: {lr: 1.0e-3, name: adamw}\n")
    cfg = config.load_config(path, ["epochs=2", "optimizer.lr=5e-4"])
    assert cfg == {"epochs": 2, "optimizer": {"lr": 5e-4, "name": "adamw"}}
    with pytest.raises(KeyError):
        config.load_config(path, ["epoch=2"])  # typo fails loudly
    with pytest.raises(KeyError):
        config.load_config(path, ["optimizer.momentum=0.9"])


def test_checkpoints_dir_rejects_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("TSL_DATA_ROOT", str(tmp_path))
    assert config.checkpoints_dir("run1") == tmp_path / "checkpoints" / "run1"
    for bad in ("", "..", "a/b"):
        with pytest.raises(ValueError):
            config.checkpoints_dir(bad)


def _setup(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, 1, 0.5)
    return model, opt, sched


def _step(model, opt, sched):
    x = torch.randn(8, 4)
    loss = model(x).pow(2).mean() + float(np.random.random())
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()


def test_resume_continues_exactly(tmp_path):
    # Uninterrupted: 4 epochs.
    training.seed_everything(0)
    model, opt, sched = _setup()
    for _ in range(4):
        _step(model, opt, sched)
    expected = model.weight.detach().clone()

    # Interrupted after 2 epochs, then resumed in a "new process".
    training.seed_everything(0)
    model, opt, sched = _setup()
    ckpt = training.Checkpointer(tmp_path)
    for epoch in range(2):
        _step(model, opt, sched)
        ckpt.save_last(model, opt, sched, epoch)
    training.seed_everything(123)  # resume must restore the RNG, not rely on this
    model, opt, sched = _setup(seed=99)
    start, _ = training.Checkpointer(tmp_path).resume(model, opt, sched)
    assert start == 2
    for _ in range(start, 4):
        _step(model, opt, sched)
    assert torch.allclose(model.weight, expected)
    assert sched.last_epoch == 4


def test_fresh_run_starts_at_zero(tmp_path):
    model, opt, sched = _setup()
    assert training.Checkpointer(tmp_path).resume(model, opt, sched) == (0, {})


def test_best_only_on_improvement(tmp_path):
    model, _, _ = _setup()
    ckpt = training.Checkpointer(tmp_path)
    assert ckpt.save_best(model, 10.0)
    assert not ckpt.save_best(model, 9.0)
    assert not ckpt.save_best(model, 10.0)
    assert ckpt.save_best(model, 12.5)
    # A new Checkpointer (resumed process) remembers the best metric.
    assert training.Checkpointer(tmp_path).best_metric == 12.5
    assert torch.load(tmp_path / "best.pt", weights_only=False)["metric"] == 12.5
    assert not (tmp_path / "best.pt.tmp").exists()


def test_pick_device_respects_preference():
    assert training.pick_device("cpu") == torch.device("cpu")
