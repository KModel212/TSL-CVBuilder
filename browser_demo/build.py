"""Build the static, in-browser web demo into one folder (default build/browser_demo/).

    python browser_demo/build.py [--out build/browser_demo] [--model models/ckd/ckd_a70_t2_seed0.onnx]

The output runs with no server: MediaPipe Holistic and the ONNX model run in the visitor's
browser, so it can be hosted as a Hugging Face Static Space (or GitHub Pages). It holds:

- index.html, app.js, src/*.js      from browser_demo/
- style.css                         copied from web/static/ (one stylesheet for both demos)
- model.onnx                        the published CKD export (no dataset content)
- model_config.json                 feature settings, labels and every constant the JS port
                                    needs, read from the Python code so the two cannot drift
- vocab.json                        the 184 words (Thai names, categories) and their example clips
- clips/<clip id>.mp4               ONLY the clips in data/preview_demo/
- README.md                         the Space card (browser_demo/space_README.md)
- vendor/                           pinned MediaPipe and onnxruntime-web files from
                                    browser_demo/node_modules (`npm ci` first), so the page
                                    needs no third-party CDN

The raw TSL-ONE-S videos are never read or copied (AGENTS.md, Section 2): example clips come
only from data/preview_demo/<NNN>_<Gloss_name>/<clip id>.mp4. The folder name minus its
number prefix is matched to a dataset gloss (case, spaces, "_" and "-" ignored). The prefix
is NOT the dataset gloss ID or class index, so it is not used.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # web/, pipelines/ (src/ comes from the installed tsl package)

from tsl import data
from tsl import keypoints as tsl_kp
from tsl import mediapipe_holistic as mph

HERE = Path(__file__).resolve().parent
PREVIEW_DIR = ROOT / "data" / "preview_demo"
DEFAULT_MODEL = ROOT / "models" / "ckd" / "ckd_a70_t2_seed0.onnx"
META_KEY = "tsl_c_light"  # pipelines/c_light/export_onnx.py (imports torch, so not imported here)
SOURCES = ["index.html", "app.js", "src"]
NODE_MODULES = HERE / "node_modules"
# (package, files inside it, folder under vendor/): only what the page loads
VENDOR = [
    ("@mediapipe/tasks-vision", ["vision_bundle.mjs", "wasm/vision_wasm_internal.js",
                                 "wasm/vision_wasm_internal.wasm"], "mediapipe"),
    ("onnxruntime-web", ["dist/ort.wasm.min.mjs", "dist/ort-wasm-simd-threaded.mjs",
                         "dist/ort-wasm-simd-threaded.wasm"], "ort"),
]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def preview_clips(preview_dir: Path = PREVIEW_DIR) -> dict[str, list[Path]]:
    """gloss -> sorted clip files from data/preview_demo/. Fails on a folder that matches no gloss."""
    by_norm = {_norm(g): g for g in data.classes()}
    out: dict[str, list[Path]] = {}
    for folder in sorted(p for p in preview_dir.iterdir() if p.is_dir()):
        prefix, _, name = folder.name.partition("_")
        gloss = by_norm.get(_norm(name)) if prefix.isdigit() else None
        if gloss is None:
            raise SystemExit(f"{folder.name}: no dataset gloss matches this folder name")
        clips = sorted(folder.glob("*.mp4"))
        if clips:
            out.setdefault(gloss, []).extend(clips)
    return out


def read_model(path: Path) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    if META_KEY not in meta:
        raise SystemExit(f"{path}: no Pipeline C metadata ({META_KEY})")
    info = json.loads(meta[META_KEY])
    if info["labels"] != list(data.classes()):
        raise SystemExit(f"{path}: labels differ from tsl.data.classes()")
    return info


def model_config(info: dict) -> dict:
    """Everything browser_demo/src/*.js needs, taken from the Python modules it ports."""
    from pipelines.c_light.features import feature_cfg, hand_columns
    from web import activity
    from web import app as web_app

    features = feature_cfg(info["features"])
    joints = features["joints"]
    idx = tsl_kp.JOINT_SETS[joints]
    ls, rs = tsl_kp._shoulder_cols(idx)
    left, right = hand_columns(joints)
    ints = lambda a: [int(v) for v in np.asarray(a)]
    return {
        "model_file": "model.onnx",
        "input_name": "x",
        "features": features,
        "in_dim": int(info["in_dim"]),
        "labels": info["labels"],
        "points": {
            "n": mph.N_POINTS,
            **{name: [sl.start, sl.stop] for name, sl in mph.PARTS.items()},
        },
        "prepare": {
            "joint_idx": ints(idx),
            "part_cols": {name: ints(cols) for name, cols in tsl_kp._parts(idx).items()},
            "shoulder_cols": [ls, rs],
            "max_gap": tsl_kp.MAX_GAP,
            "interp_conf": tsl_kp.INTERP_CONF,
            "shoulder_vis": tsl_kp.SHOULDER_VIS,
        },
        "hand_cols": {"left": ints(left), "right": ints(right)},
        "activity": {
            "raise_line": activity.RAISE_LINE,
            "start_frames": activity.START_FRAMES,
            "end_seconds": activity.END_SECONDS,
            "min_conf": activity.MIN_CONF,
            "wrist": activity.WRIST,
            "l_shoulder": activity.L_SHOULDER,
            "r_shoulder": activity.R_SHOULDER,
        },
        "stream": {
            "window_s": web_app.WINDOW_SECONDS,
            "min_s": web_app.MIN_SECONDS,
            "predict_stride": web_app.PREDICT_STRIDE,
            "status_stride": web_app.STATUS_STRIDE,
            "top_k": web_app.TOP_K,
        },
        "mediapipe": {
            "version": mph.MEDIAPIPE_VERSION,
            "model_url": mph.MODEL_URL,
            "options": mph.OPTIONS,
        },
    }


def vocab(clips: dict[str, list[Path]]) -> dict:
    from web import reference

    words = []
    for w in reference.vocabulary():
        files = clips.get(w["gloss"], [])
        words.append({**w, "clips": [f.stem for f in files], "total": len(files)})
    return {"words": words, "categories": reference.categories()}


def copy_vendor(out: Path) -> None:
    """Pinned browser libraries from browser_demo/node_modules (run `npm ci` there first)."""
    pkg = NODE_MODULES / "@mediapipe" / "tasks-vision" / "package.json"
    if not pkg.is_file():
        raise SystemExit(f"{NODE_MODULES} is missing: run `npm ci` in browser_demo/ first")
    version = json.loads(pkg.read_text())["version"]
    if version != mph.MEDIAPIPE_VERSION:  # same MediaPipe as training (tsl/mediapipe_holistic.py)
        raise SystemExit(f"@mediapipe/tasks-vision {version} installed, need {mph.MEDIAPIPE_VERSION}")
    for package, files, folder in VENDOR:
        for name in files:
            dest = out / "vendor" / folder / name.removeprefix("dist/")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(NODE_MODULES / package / name, dest)


def build(out: Path, model: Path = DEFAULT_MODEL, preview_dir: Path = PREVIEW_DIR) -> dict:
    info = read_model(model)
    clips = preview_clips(preview_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in SOURCES:
        src = HERE / name
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, out / name)
    shutil.copy2(ROOT / "web" / "static" / "style.css", out / "style.css")
    shutil.copy2(HERE / "space_README.md", out / "README.md")
    shutil.copy2(model, out / "model.onnx")
    copy_vendor(out)
    (out / "clips").mkdir()
    preview_root = preview_dir.resolve()
    for files in clips.values():
        for f in files:
            if preview_root not in f.resolve().parents:
                raise SystemExit(f"{f}: refusing a clip from outside {preview_dir}")
            shutil.copy2(f, out / "clips" / f.name)
    config = model_config(info)
    voc = vocab(clips)
    (out / "model_config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    (out / "vocab.json").write_text(json.dumps(voc, ensure_ascii=False), encoding="utf-8")
    return {"words_with_clips": sum(bool(w["clips"]) for w in voc["words"]), "clips": sum(map(len, clips.values()))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "build" / "browser_demo")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()
    stats = build(args.out, args.model)
    print(f"Built {args.out}: {stats['words_with_clips']} words with {stats['clips']} example clips")


if __name__ == "__main__":
    main()
