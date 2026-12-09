"""The web demo must agree with training: labels and keypoint preparation (synthetic data)."""

import asyncio
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi import HTTPException

from tsl import data, keypoints
from tsl import mediapipe_holistic as mph
from web import app, reference
from web.registry import _build_spec
from web import keypoints as web_kp


def test_labels_follow_training_class_order():
    assert app.labels == list(data.classes())


# models.json lists only C; A's config is checked too, for when it returns to the page
@pytest.mark.parametrize("entry", [
    {"id": "a_stgcn", "input": "keypoints", "config": "configs/a_stgcn.yaml", "backend": "mock"},
    {"id": "c_light", "input": "keypoints", "config": "configs/c_light.yaml", "backend": "c_light"},
], ids=lambda e: e["id"])
def test_keypoint_clip_is_prepared_like_training(entry):
    spec = _build_spec(entry)
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.2, 0.8, (40, mph.N_POINTS, 4)).astype(np.float32)
    rgb = np.zeros((360, 480, 3), np.uint8)
    records = [app.FrameRecord(i / 15, rgb, frame) for i, frame in enumerate(raw)]
    expected = keypoints.resample(keypoints.prepare(raw, 480, 360, spec.joints), spec.frames)
    np.testing.assert_array_equal(app.build_clip(records, spec), expected)


def test_ckd_loads_from_the_repo():
    """CKD ships in models/ckd/, so the page can offer it without TSL_DATA_ROOT."""
    pytest.importorskip("onnxruntime")
    spec = app.registry.spec("ckd")
    raw = np.random.default_rng(0).uniform(0.2, 0.8, (40, mph.N_POINTS, 4)).astype(np.float32)
    rgb = np.zeros((360, 480, 3), np.uint8)
    clip = app.build_clip([app.FrameRecord(i / 15, rgb, f) for i, f in enumerate(raw)], spec)
    top = app.registry.get("ckd").predict(clip, 5)
    assert len(top) == 5 and all(g in app.labels for g, _ in top)


def test_skeleton_is_compact_json():
    kp = np.zeros((mph.N_POINTS, 4), np.float32)
    kp[mph.POSE, :2] = 0.5
    kp[mph.POSE, 3] = 0.9
    kp[11, 3] = 0.1  # left shoulder not visible
    kp[mph.RIGHT_HAND, :2] = 0.25
    kp[mph.RIGHT_HAND, 3] = 1.0
    out = web_kp.skeleton(kp)
    assert len(out["pose"]) == web_kp.N_SKELETON_POSE
    assert out["pose"][11] is None and out["pose"][12] == [0.5, 0.5]
    assert out["left"] is None
    assert out["right"] == [[0.25, 0.25]] * mph.N_HAND
    json.dumps(out)


def test_page_busts_the_cache_of_its_assets():
    html = app.index().body.decode()
    for name in app.ASSETS:
        assert f'"/static/{name}?v=' in html


def test_rgb_clip_shape():
    spec = _build_spec({"id": "b_rgb", "input": "rgb", "config": "configs/b_rgb.yaml", "backend": "mock"})
    frame = app.FrameRecord(0.0, np.zeros((360, 480, 3), np.uint8),
                            np.zeros((mph.N_POINTS, 4), np.float32))
    assert app.build_clip([frame] * 5, spec).shape == (spec.frames, spec.size, spec.size, 3)


# ---------- tutor: word list and reference clips (synthetic videos, no dataset files) ----------

@pytest.fixture
def clips_dir(tmp_path, monkeypatch):
    """Fake video folder holding one empty file per train/val/test clip; empty cache dir."""
    videos = tmp_path / "videos"
    videos.mkdir()
    for split in data.SPLITS:
        for clip in data.load_split(split):
            (videos / f"{clip.video_id}.mp4").touch()
    monkeypatch.setenv(reference.VIDEOS_ENV, str(videos))
    monkeypatch.setenv(mph.MODEL_CACHE_ENV, str(tmp_path / "cache"))
    reference.vocabulary.cache_clear()
    reference.allowed_ids.cache_clear()
    yield videos
    reference.vocabulary.cache_clear()
    reference.allowed_ids.cache_clear()


def _get(video_id, host="127.0.0.1"):
    request = SimpleNamespace(client=SimpleNamespace(host=host))
    return asyncio.run(app.get_reference(video_id, request))


def _status(video_id, host="127.0.0.1"):
    with pytest.raises(HTTPException) as err:
        _get(video_id, host)
    return err.value.status_code


def test_vocab_lists_every_class_with_train_clips_only(clips_dir):
    words = app.get_vocab()["words"]
    assert [w["gloss"] for w in words] == app.labels
    train = {c.video_id: c.gloss for c in data.load_split("train")}
    for w in words:
        assert w["clips"] and w["total"] == len(w["clips"])
        assert all(train[v] == w["gloss"] for v in w["clips"])


def test_vocab_skips_missing_videos(clips_dir):
    first = data.load_split("train")[0]
    (clips_dir / f"{first.video_id}.mp4").unlink()
    word = next(w for w in reference.vocabulary() if w["gloss"] == first.gloss)
    assert first.video_id not in word["clips"]
    assert word["total"] == len(word["clips"]) + 1


@pytest.mark.parametrize("split", ["val", "test"])
def test_reference_never_serves_val_or_test(clips_dir, split):
    assert _status(data.load_split(split)[0].video_id) == 404


@pytest.mark.parametrize("video_id", ["nope", "../.env", "..%2F.env"])
def test_reference_rejects_unknown_ids(clips_dir, video_id):
    assert _status(video_id) == 404


def test_reference_only_for_localhost(clips_dir, monkeypatch):
    video_id = data.load_split("train")[0].video_id
    monkeypatch.delenv(app.SHARE_CLIPS_ENV, raising=False)
    assert _status(video_id, host="192.168.1.20") == 403


def test_reference_without_ffmpeg(clips_dir, monkeypatch):
    monkeypatch.setattr(reference, "ffmpeg_path", lambda: None)
    assert _status(data.load_split("train")[0].video_id) == 503


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_reference_transcodes_to_h264_once(clips_dir):
    video_id = data.load_split("train")[0].video_id
    src = clips_dir / f"{video_id}.mp4"
    subprocess.run(  # synthetic MPEG-4 Part 2 clip, like the dataset's codec
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
         "testsrc=duration=0.5:size=64x72:rate=10", "-c:v", "mpeg4", str(src)],
        check=True,
    )
    path = _get(video_id).path
    codec = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert codec == "h264"
    mtime = path.stat().st_mtime_ns
    assert _get(video_id).path == path and path.stat().st_mtime_ns == mtime  # cached


def test_every_class_has_a_thai_name():
    th = reference.thai_names()
    assert set(th) == set(app.labels)
    assert all(name.strip() for name in th.values())
    assert len(set(th.values())) == len(th)  # no two words share a Thai name


def test_vocab_carries_thai_names(clips_dir):
    th = reference.thai_names()
    assert all(w["th"] == th[w["gloss"]] for w in reference.vocabulary())


def test_every_word_has_a_known_category(clips_dir):
    known = {c["id"] for c in reference.categories()}
    words = reference.vocabulary()
    assert all(w["category"] in known for w in words)
    assert {w["category"] for w in words} == known  # no empty category in the menu
    assert all(w["order"] == data.gloss_id(w["clips"][0]) for w in words)
