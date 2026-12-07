"""The web demo must agree with training: labels and keypoint preparation (synthetic data)."""

import numpy as np
import pytest

pytest.importorskip("fastapi")

from tsl import data, keypoints
from tsl import mediapipe_holistic as mph
from web import app


def test_labels_follow_training_class_order():
    assert app.labels == list(data.classes())


@pytest.mark.parametrize("model_id", ["a_stgcn", "c_light"])
def test_keypoint_clip_is_prepared_like_training(model_id):
    spec = app.registry.spec(model_id)
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.2, 0.8, (40, mph.N_POINTS, 4)).astype(np.float32)
    rgb = np.zeros((360, 480, 3), np.uint8)
    records = [app.FrameRecord(i / 15, rgb, frame) for i, frame in enumerate(raw)]
    expected = keypoints.resample(keypoints.prepare(raw, 480, 360, spec.joints), spec.frames)
    np.testing.assert_array_equal(app.build_clip(records, spec), expected)


def test_rgb_clip_shape():
    spec = app.registry.spec("b_rgb")
    frame = app.FrameRecord(0.0, np.zeros((360, 480, 3), np.uint8),
                            np.zeros((mph.N_POINTS, 4), np.float32))
    assert app.build_clip([frame] * 5, spec).shape == (spec.frames, spec.size, spec.size, 3)
