"""The static browser demo (browser_demo/) must prepare keypoints exactly like training.

Its JS port is checked against the Python code on synthetic keypoints (gaps, missing hands,
low confidence, no shoulders) and, when the Python mediapipe is installed, on keypoints
extracted from the public preview clips. Needs Node and `npm ci` in browser_demo/.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("fastapi")

from browser_demo import build
from pipelines.c_light.features import clip_features
from tsl import data
from tsl import keypoints as tsl_kp
from tsl import mediapipe_holistic as mph
from web.activity import SigningDetector

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "browser_demo"
TOL = 1e-4


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    if not (build.NODE_MODULES / "@mediapipe" / "tasks-vision").is_dir():
        pytest.skip("run `npm ci` in browser_demo/ first")
    out = tmp_path_factory.mktemp("site") / "browser_demo"
    build.build(out)
    return out


def test_site_has_only_preview_clips(site):
    clips = sorted(p.name for p in (site / "clips").iterdir())
    preview = sorted(p.name for p in build.PREVIEW_DIR.rglob("*.mp4"))
    assert clips == preview and len(clips) == 29


def test_vocab_maps_every_preview_folder_to_its_gloss(site):
    vocab = json.loads((site / "vocab.json").read_text(encoding="utf-8"))
    assert [w["gloss"] for w in vocab["words"]] == list(data.classes())
    with_clips = {w["gloss"]: w["clips"] for w in vocab["words"] if w["clips"]}
    assert len(with_clips) == 29
    assert with_clips["Thor Mon-Tho"] == ["thsl_87250_01"]  # folder 068_Thor_Mon_Tho
    assert with_clips["Laos"] == ["thsl_4357_01"]


def test_folder_that_matches_no_gloss_stops_the_build(tmp_path):
    (tmp_path / "001_Not_a_sign").mkdir()
    with pytest.raises(SystemExit):
        build.preview_clips(tmp_path)


def test_config_matches_the_model_and_python(site):
    cfg = json.loads((site / "model_config.json").read_text(encoding="utf-8"))
    assert cfg["labels"] == list(data.classes())
    assert cfg["prepare"]["joint_idx"] == tsl_kp.JOINT_SETS[cfg["features"]["joints"]].tolist()
    assert cfg["mediapipe"]["version"] == mph.MEDIAPIPE_VERSION
    assert (site / "README.md").read_text(encoding="utf-8").count("sdk: static") == 1


# --- JS parity ---------------------------------------------------------------------------


def _synthetic_cases() -> list[tuple[str, np.ndarray, int, int]]:
    rng = np.random.default_rng(0)
    cases = []
    for t in (1, 5, 37, 75):
        raw = rng.uniform(0.2, 0.8, (t, mph.N_POINTS, 4)).astype(np.float32)
        raw[..., 3] = rng.uniform(0, 1, (t, mph.N_POINTS))
        raw[:, mph.LEFT_HAND.start:mph.FACE.stop, 3] = 1.0
        if t > 20:  # hand gaps: short ones are filled, long ones and edges stay missing
            raw[3:6, mph.LEFT_HAND] = 0
            raw[10:25, mph.RIGHT_HAND] = 0
            raw[:2, mph.FACE] = 0
            raw[-3:, mph.LEFT_HAND] = 0
        cases.append((f"random_t{t}", raw, 640, 480))
    no_shoulders = rng.uniform(0.2, 0.8, (20, mph.N_POINTS, 4)).astype(np.float32)
    no_shoulders[:, 11:13, 3] = 0
    cases.append(("no_shoulders", no_shoulders, 480, 640))
    low_vis = rng.uniform(0.2, 0.8, (20, mph.N_POINTS, 4)).astype(np.float32)
    low_vis[:, 11:13, 3] = 0.3  # only the conf > 0 fallback finds shoulders
    cases.append(("low_shoulder_visibility", low_vis, 640, 360))
    cases.append(("all_missing", np.zeros((12, mph.N_POINTS, 4), np.float32), 640, 480))
    return cases


def _preview_cases(n: int = 2) -> list[tuple[str, np.ndarray, int, int]]:
    """Keypoints of the first n preview clips, extracted like preprocess/extract_mediapipe.py."""
    try:
        import cv2
        import mediapipe as mp
        landmarker_path = mph.model_path()
    except Exception:  # noqa: BLE001 - mediapipe / opencv missing, or no network for the .task file
        return []
    try:
        mph.make_holistic_landmarker(landmarker_path).close()
    except Exception:  # noqa: BLE001 - e.g. no libEGL on a headless machine
        return []
    out = []
    for clip in sorted(build.PREVIEW_DIR.rglob("*.mp4"))[:n]:
        cap = cv2.VideoCapture(str(clip))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frames, i = [], 0
        with mph.make_holistic_landmarker(landmarker_path) as lm:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                frames.append(mph.result_to_array(lm.detect_for_video(image, round(i * 1000 / fps))))
                i += 1
        h, w = rgb.shape[:2]
        out.append((f"preview_{clip.parent.name}", np.stack(frames), w, h))
    return out


def _activity_sequences() -> list[dict]:
    width, height = 640, 480
    seqs = []
    for name, shoulders_conf in (("raise_and_lower", 0.9), ("no_body", 0.1)):
        frames, ts = [], []
        for i in range(40):
            kp = np.zeros((mph.N_POINTS, 4), np.float32)
            kp[11] = (0.6, 0.5, 0, shoulders_conf)
            kp[12] = (0.4, 0.5, 0, shoulders_conf)
            up = 5 <= i < 20 and i != 12  # one dropped frame mid-sign
            kp[mph.RIGHT_HAND.start] = (0.45, 0.4 if up else 0.9, 0, 1.0)
            frames.append(kp)
            ts.append(i / 15)
        det = SigningDetector()
        expected = []
        for kp, t in zip(frames, ts):
            u = det.update(kp, width, height, t)
            expected.append([u.signing, u.started, u.ended, u.body])
        seqs.append({"name": name, "width": width, "height": height, "t": ts,
                     "frames": [f.ravel().tolist() for f in frames], "expected": expected})
    return seqs


def _fixtures(site: Path) -> dict:
    import onnxruntime as ort

    cfg = json.loads((site / "model_config.json").read_text(encoding="utf-8"))
    fc = cfg["features"]
    sess = ort.InferenceSession(str(site / cfg["model_file"]), providers=["CPUExecutionProvider"])
    cases = []
    for name, raw, w, h in _synthetic_cases() + _preview_cases():
        prepared = tsl_kp.prepare(raw, w, h, fc["joints"])
        feats = clip_features(tsl_kp.resample(prepared, fc["frames"]), fc)
        logits = sess.run(None, {cfg["input_name"]: feats[None]})[0][0]
        cases.append({"name": name, "t": len(raw), "width": w, "height": h,
                      "raw": raw.ravel().tolist(), "prepared": prepared.ravel().tolist(),
                      "features": feats.ravel().tolist(), "logits": logits.tolist(),
                      "top1": int(np.argmax(logits))})
    return {"cases": cases, "activity": _activity_sequences()}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_js_port_matches_python(site, tmp_path):
    if not (DEMO / "node_modules" / "onnxruntime-node").is_dir():
        pytest.skip("run `npm ci` in browser_demo/ first")
    fixtures = _fixtures(site)
    path = tmp_path / "fixtures.json"
    path.write_text(json.dumps(fixtures))
    proc = subprocess.run(
        ["node", str(DEMO / "tests" / "parity.mjs"), str(path), str(site)],
        capture_output=True, text=True, check=False, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    for want, res in zip(fixtures["cases"], got["cases"], strict=True):
        assert res["prepared"] < TOL, (want["name"], "prepare", res["prepared"])
        assert res["features"] < TOL, (want["name"], "features", res["features"])
        assert res["logits"] < 1e-3, (want["name"], "logits", res["logits"])
        assert res["top1"] == want["top1"], want["name"]
    for want, res in zip(fixtures["activity"], got["activity"], strict=True):
        assert res["got"] == want["expected"], want["name"]
