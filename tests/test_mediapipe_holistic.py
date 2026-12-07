"""result_to_array / clip_stats on fake landmarker results (no signer data)."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from tsl import mediapipe_holistic as mph


def lms(n, base, visibility=None):
    return [NS(x=base + k, y=base + k + 0.5, z=-k, visibility=visibility) for k in range(n)]


def result(pose=True, left=True, right=True, face=True, pose_vis=0.8):
    return NS(
        pose_landmarks=lms(33, 1000, pose_vis) if pose else [],
        left_hand_landmarks=lms(21, 2000) if left else [],
        right_hand_landmarks=lms(21, 3000) if right else [],
        face_landmarks=lms(478, 4000) if face else [],
    )


def test_layout_constants():
    assert mph.N_POINTS == 553
    assert (mph.POSE, mph.LEFT_HAND, mph.RIGHT_HAND, mph.FACE) == (
        slice(0, 33), slice(33, 54), slice(54, 75), slice(75, 553))


def test_shape_dtype_and_order():
    a = mph.result_to_array(result())
    assert a.shape == (553, 4) and a.dtype == np.float32
    for part, base in [(mph.POSE, 1000), (mph.LEFT_HAND, 2000),
                       (mph.RIGHT_HAND, 3000), (mph.FACE, 4000)]:
        block = a[part]
        assert block[0, 0] == base and block[-1, 0] == base + len(block) - 1
        assert block[3, 1] == base + 3.5 and block[3, 2] == -3


def test_pose_conf_is_visibility_hands_face_are_one():
    a = mph.result_to_array(result(pose_vis=0.25))
    assert np.all(a[mph.POSE, 3] == 0.25)
    for part in (mph.LEFT_HAND, mph.RIGHT_HAND, mph.FACE):
        assert np.all(a[part, 3] == 1.0)


@pytest.mark.parametrize("missing", ["pose", "left", "right", "face"])
def test_missing_part_is_all_zero(missing):
    a = mph.result_to_array(result(**{missing: False}))
    part = {"pose": mph.POSE, "left": mph.LEFT_HAND,
            "right": mph.RIGHT_HAND, "face": mph.FACE}[missing]
    assert np.all(a[part] == 0)
    others = np.delete(a, np.arange(part.start, part.stop), axis=0)
    assert np.all(others[:, 3] > 0)


def test_nothing_detected():
    a = mph.result_to_array(result(False, False, False, False))
    assert not a.any()


def test_wrong_landmark_count_raises():
    r = result()
    r.left_hand_landmarks = r.left_hand_landmarks[:20]
    with pytest.raises(ValueError):
        mph.result_to_array(r)


def test_clip_stats_detection_rates():
    from preprocess.extract_mediapipe import clip_stats

    clip = np.stack([mph.result_to_array(result()),
                     mph.result_to_array(result(left=False)),
                     mph.result_to_array(result(left=False, face=False)),
                     mph.result_to_array(result(right=False))])
    s = clip_stats(clip)
    assert s["frames"] == 4
    assert s["detection_rate"] == {"pose": 1.0, "left_hand": 0.5,
                                   "right_hand": 0.75, "face": 0.75}
