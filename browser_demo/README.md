# Static web demo (runs in the browser)

The same lesson page as `web/`, with no server: MediaPipe Holistic
(`@mediapipe/tasks-vision`, the same version as the pinned Python `mediapipe`) and the CKD
ONNX model (`onnxruntime-web`) run in the visitor's browser. It can be hosted for free as a
Hugging Face **Static** Space or on GitHub Pages. The camera video never leaves the device.

```bash
(cd browser_demo && npm ci)              # once: pinned MediaPipe + onnxruntime-web
python browser_demo/build.py            # -> build/browser_demo/ (about 62 MB)
python -m http.server -d build/browser_demo 8000   # open http://localhost:8000
```

`getUserMedia` needs HTTPS or localhost, so open it on localhost or a hosted HTTPS URL.

## What is where

| File | Role | Python it ports |
| --- | --- | --- |
| `src/pipeline.js` | prepare, resample, features | `tsl.keypoints.prepare()`, `resample()`, `pipelines/c_light/features.py` |
| `src/activity.js` | signing start/end gate | `web/activity.py` |
| `src/holistic.js` | MediaPipe setup, (553, 4) layout, skeleton | `tsl/mediapipe_holistic.py`, `web/keypoints.py` |
| `src/engine.js` | the per-frame loop | `/ws/predict` in `web/app.py` |
| `app.js`, `index.html` | the page | forked from `web/static/` (same UI, no WebSocket) |
| `build.py` | builds the site folder | reads indices and constants from the Python modules into `model_config.json` |

`style.css` is copied from `web/static/` at build time.

## Keeping it in step with Python

AGENTS.md requires the demo to prepare keypoints exactly like training. The JS is a port,
so `tests/test_browser_demo.py` runs `browser_demo/tests/parity.mjs` (Node) against
Python outputs: `prepare`, `resample`, features, model logits and the signing detector must
match. Run it after changing either side:

```bash
python -m pytest tests/test_browser_demo.py   # after `npm ci` in browser_demo/
```

It covers synthetic keypoints (gaps, missing hands, low confidence, no shoulders) and, when
the Python `mediapipe` runs on the machine, keypoints from two preview clips. On 2026-12-09
the largest differences were 5e-7 (prepared keypoints and features) and 1.4e-6 (logits).

## Libraries

`build.py` copies the pinned `@mediapipe/tasks-vision` (must equal the Python
`mediapipe` version, or the build stops) and `onnxruntime-web` files from
`browser_demo/node_modules/` into `vendor/`, so the page loads nothing from a third-party
CDN. Only the MediaPipe `.task` model is fetched from Google's storage at run time (the
same URL the Python code uses).

## Example clips

Only `data/preview_demo/<NNN>_<Gloss_name>/*.mp4` is published. The folder name without the
number is matched to a dataset gloss (the number is not a gloss ID); the build stops if a
folder matches none. The raw TSL-ONE-S videos are never read.

## Deploying to a Hugging Face Static Space

1. Create a Space with SDK **Static**.
2. `python browser_demo/build.py`, then upload everything in `build/browser_demo/` (the
   Space's Files tab: Add file, Upload files; or `hf upload <owner>/<space> build/browser_demo . --repo-type space`).
   `README.md` in the folder is the Space card and sets `sdk: static`.
