"""FastAPI server for the live TSL recognition demo.

Run with:  uvicorn web.app:app --reload
"""

from __future__ import annotations

import io
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .labels import load_labels
from .registry import ModelLoadError, ModelRegistry

STATIC_DIR = Path(__file__).resolve().parent / "static"
PREDICT_STRIDE = 4  # predict once every N new frames
TOP_K = 5

labels = load_labels()
registry = ModelRegistry(labels)

app = FastAPI(title="TSL Live Demo")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/labels")
def get_labels() -> list[str]:
    return labels


@app.get("/api/models")
def get_models() -> dict:
    return {"default": registry.default_id, "models": registry.list()}


def _decode_jpeg(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


@app.websocket("/ws/predict")
async def ws_predict(ws: WebSocket) -> None:
    await ws.accept()

    model_id = ws.query_params.get("model") or registry.default_id
    model = None
    buffer: deque[np.ndarray] = deque(maxlen=1)
    since_last = 0

    async def switch_model(new_id: str) -> None:
        nonlocal model, model_id, buffer, since_last
        await ws.send_json({"type": "loading", "model_id": new_id})
        try:
            new_model = await run_in_threadpool(registry.get, new_id)
        except ModelLoadError as e:
            await ws.send_json({"type": "error", "message": str(e), "model_id": model_id})
            return
        model, model_id = new_model, new_id
        buffer = deque(maxlen=model.clip_len)
        since_last = 0
        await ws.send_json(
            {"type": "model_changed", "model_id": model_id, "clip_len": model.clip_len}
        )

    await switch_model(model_id)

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
                    since_last = 0
                continue

            frame_bytes = msg.get("bytes")
            if not frame_bytes or model is None:
                continue
            try:
                frame = await run_in_threadpool(_decode_jpeg, frame_bytes)
            except Exception:
                continue
            buffer.append(frame)
            since_last += 1

            if len(buffer) < model.clip_len or since_last < PREDICT_STRIDE:
                continue
            since_last = 0

            current_model, current_id = model, model_id
            t0 = time.perf_counter()
            top = await run_in_threadpool(current_model.predict, list(buffer), TOP_K)
            latency_ms = (time.perf_counter() - t0) * 1000
            await ws.send_json(
                {
                    "type": "prediction",
                    "model_id": current_id,
                    "top": [{"gloss": g, "prob": p} for g, p in top],
                    "latency_ms": round(latency_ms, 1),
                    "frames_buffered": len(buffer),
                }
            )
    except WebSocketDisconnect:
        pass
