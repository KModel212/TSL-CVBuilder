"""FastAPI server for the live TSL recognition demo / sign tutor.

Pick a word on the left, copy its reference clip (web/reference.py), and the webcam
prediction runs as before.

Run with:  uvicorn web.app:app --reload
"""

from __future__ import annotations

import io
import json
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from tsl import keypoints as tsl_kp
from tsl import mediapipe_holistic as mph

from . import keypoints as kp
from . import reference
from .activity import SigningDetector
from .labels import load_labels
from .registry import ModelLoadError, ModelRegistry, ModelSpec

STATIC_DIR = Path(__file__).resolve().parent / "static"
WINDOW_SECONDS = 2.5  # rolling buffer length (proposal 7b: last 2-3 s)
MIN_SECONDS = 1.0  # don't predict before this much is buffered
PREDICT_STRIDE = 4  # predict once every N new frames
STATUS_STRIDE = 4  # while not predicting, report signing status every N frames
TOP_K = 5

labels = load_labels()
registry = ModelRegistry(labels)
MEDIAPIPE = kp.mediapipe_available()

app = FastAPI(title="TSL Live Demo")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def revalidate_page(request: Request, call_next):
    """The page and its JS/CSS must be checked on every load, or a browser keeps running an
    old app.js after an update (the ETag makes an unchanged file a cheap 304)."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


ASSETS = ("app.js", "style.css")


@app.get("/")
def index() -> HTMLResponse:
    """index.html with ?v=<mtime> on its JS/CSS, so a browser can't keep an old cached copy."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for name in ASSETS:
        version = (STATIC_DIR / name).stat().st_mtime_ns
        html = html.replace(f'"/static/{name}"', f'"/static/{name}?v={version}"')
    return HTMLResponse(html)


@app.get("/api/labels")
def get_labels() -> list[str]:
    return labels


@app.get("/api/models")
def get_models() -> dict:
    return {
        "default": registry.default_id,
        "models": registry.list(),
        "mediapipe": MEDIAPIPE,
        "window_s": WINDOW_SECONDS,
    }


LOOPBACK = {"127.0.0.1", "::1", "localhost"}
SHARE_CLIPS_ENV = "TSL_WEB_SHARE_CLIPS"  # "1": also serve reference clips to other machines


@app.get("/api/vocab")
def get_vocab() -> dict:
    """Words for the tutor list, with their train-split reference clips (class order)."""
    return {
        "words": list(reference.vocabulary()),
        "categories": reference.categories(),
        "ffmpeg": reference.ffmpeg_path() is not None,
        "videos_dir_found": reference.videos_dir().is_dir(),
    }


@app.get("/api/reference/{video_id}")
async def get_reference(video_id: str, request: Request) -> FileResponse:
    # The dataset videos are private: hand them only to a browser on this machine.
    host = request.client.host if request.client else ""
    if host not in LOOPBACK and os.environ.get(SHARE_CLIPS_ENV) != "1":
        raise HTTPException(403, "Reference clips are only served to localhost")
    try:
        path = await run_in_threadpool(reference.transcoded, video_id)
    except reference.ClipError as e:
        raise HTTPException(e.status, str(e)) from e
    return FileResponse(
        path, media_type="video/mp4", headers={"Cache-Control": "private, no-store"}
    )


@dataclass
class FrameRecord:
    t: float  # seconds, server clock
    rgb: np.ndarray  # (H, W, 3) uint8, not mirrored
    keypoints: np.ndarray  # (553, 4) float32, zeros if MediaPipe is unavailable


def sample_indices(n: int, k: int) -> np.ndarray:
    """k indices spread evenly over n frames (repeats when n < k), like training sampling."""
    return np.linspace(0, n - 1, k).round().astype(int)


def build_clip(records: list[FrameRecord], spec: ModelSpec) -> np.ndarray:
    h, w = records[-1].rgb.shape[:2]
    if spec.input == "keypoints":
        # as in training: prepare every frame first, then resample to the model's length
        window = np.stack([r.keypoints for r in records])
        return tsl_kp.resample(tsl_kp.prepare(window, w, h, spec.joints), spec.frames)
    picked = [records[i] for i in sample_indices(len(records), spec.frames)]
    # rgb: one steady upper-body box for the whole window, from all buffered keypoints
    box = kp.upper_body_box(np.stack([r.keypoints for r in records]), w, h)
    return np.stack([kp.crop_resize(r.rgb, box, spec.size or 224) for r in picked])  # (T, S, S, 3)


@app.websocket("/ws/predict")
async def ws_predict(ws: WebSocket) -> None:
    await ws.accept()

    t_start = time.monotonic()
    extractor: kp.HolisticExtractor | None = None
    extractor_error: str | None = None
    buffer: deque[FrameRecord] = deque()
    mp_times: deque[float] = deque(maxlen=30)
    since_last = 0
    since_status = 0
    model = None
    spec: ModelSpec | None = None
    # Predict only while the user is signing (web/activity.py); the page can turn this off.
    detector = SigningDetector()
    gate = True
    last_body: bool | None = None

    def process_frame(data: bytes) -> tuple[FrameRecord, float]:
        nonlocal extractor, extractor_error
        rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        now = time.monotonic()
        keypoints = np.zeros((mph.N_POINTS, 4), np.float32)
        mp_ms = 0.0
        if MEDIAPIPE and extractor_error is None:
            try:
                if extractor is None:
                    extractor = kp.HolisticExtractor()
                t0 = time.perf_counter()
                keypoints = extractor(rgb, int((now - t_start) * 1000))
                mp_ms = (time.perf_counter() - t0) * 1000
            except Exception as e:  # e.g. model file download failed
                extractor_error = f"MediaPipe failed: {e}"
        return FrameRecord(now, rgb, keypoints), mp_ms

    async def switch_model(new_id: str) -> None:
        nonlocal model, spec, since_last
        await ws.send_json({"type": "loading", "model_id": new_id})
        try:
            new_spec = registry.spec(new_id)
            new_model = await run_in_threadpool(registry.get, new_id)
        except ModelLoadError as e:
            await ws.send_json(
                {"type": "error", "message": str(e), "model_id": spec.id if spec else None}
            )
            return
        model, spec = new_model, new_spec
        since_last = 0  # the frame buffer is kept: it is model-independent
        await ws.send_json({"type": "model_changed", "model": new_spec.public(loaded=True)})

    await switch_model(ws.query_params.get("model") or registry.default_id)

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("text") is not None:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "message": "invalid JSON"})
                    continue
                if data.get("type") == "set_model":
                    await switch_model(str(data.get("id")))
                elif data.get("type") == "reset":
                    buffer.clear()
                    detector.reset()
                    since_last = 0
                elif data.get("type") == "set_gate":
                    gate = bool(data.get("on", True))
                    since_last = 0
                continue

            frame_bytes = msg.get("bytes")
            if not frame_bytes or model is None or spec is None:
                continue
            try:
                record, mp_ms = await run_in_threadpool(process_frame, frame_bytes)
            except Exception:
                continue  # undecodable frame
            if mp_ms:
                mp_times.append(mp_ms)
            buffer.append(record)
            while buffer and record.t - buffer[0].t > WINDOW_SECONDS:
                buffer.popleft()
            if MEDIAPIPE and extractor_error is None:
                # every frame, so the page can draw the skeleton the models see over the webcam
                await ws.send_json({"type": "landmarks", **kp.skeleton(record.keypoints)})
            since_last += 1
            since_status += 1

            h, w = record.rgb.shape[:2]
            act = detector.update(record.keypoints, w, h, record.t)
            # without working MediaPipe there is nothing to gate on: predict as before
            gated = gate and MEDIAPIPE and extractor_error is None
            span = record.t - buffer[0].t
            if act.started:
                since_last = 0
            if gated and not act.signing and not act.ended:
                if act.body != last_body or since_status >= STATUS_STRIDE:
                    since_status, last_body = 0, act.body
                    await ws.send_json(
                        {
                            "type": "activity",
                            "signing": False,
                            "body": act.body,
                            "detected": kp.detected(record.keypoints),
                            "mediapipe_ms": round(float(np.mean(mp_times)), 1) if mp_times else None,
                            "mediapipe_error": extractor_error,
                        }
                    )
                continue
            # a sign that just ended gets one last prediction over the whole sign
            final = gated and act.ended
            if span < MIN_SECONDS or (since_last < PREDICT_STRIDE and not final):
                continue
            since_last = since_status = 0
            last_body = act.body

            cur_model, cur_spec = model, spec
            records = list(buffer)
            t0 = time.perf_counter()
            clip = await run_in_threadpool(build_clip, records, cur_spec)
            prep_ms = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            top = await run_in_threadpool(cur_model.predict, clip, TOP_K)
            model_ms = (time.perf_counter() - t0) * 1000
            await ws.send_json(
                {
                    "type": "prediction",
                    "model_id": cur_spec.id,
                    "top": [{"gloss": g, "prob": p} for g, p in top],
                    "model_ms": round(model_ms, 1),
                    "prep_ms": round(prep_ms, 1),
                    "mediapipe_ms": round(float(np.mean(mp_times)), 1) if mp_times else None,
                    "mediapipe": MEDIAPIPE and extractor_error is None,
                    "mediapipe_error": extractor_error,
                    "detected": kp.detected(record.keypoints),
                    "frames_buffered": len(records),
                    "window_s": round(span, 2),
                    "clip_shape": list(clip.shape),
                    "signing": act.signing or not gated,
                    "gated": gated,
                    "final": final,
                    "body": act.body,
                }
            )
    except WebSocketDisconnect:
        pass
    finally:
        if extractor is not None:
            extractor.close()
