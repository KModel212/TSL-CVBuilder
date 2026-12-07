# TSL-CVBuilder

## Web demo (live webcam)

A web page that runs a Thai Sign Language (TSL) model live from the webcam. It shows:

- The model's prediction (top-1 and top-5).
- A history of recognised words.
- Latency for each model.

You can switch between models instantly from the page.

### Install and run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn web.app:app --reload
```

Open http://localhost:8000, then press **Start** and allow camera access.

- Switch models with the dropdown or keys `1` / `2` / `3`.
- `Space` starts or stops.

### Adding or swapping models

Models are registered in [web/models.json](web/models.json). The first entry is the default:

```json
[
  {"id": "model_a", "name": "I3D", "backend": "torch", "checkpoint": "checkpoints/i3d.pt", "clip_len": 32},
  {"id": "model_b", "name": "SlowFast", "backend": "torch", "checkpoint": "checkpoints/slowfast.pt", "clip_len": 32},
  {"id": "model_c", "name": "Pose-GCN", "backend": "torch", "checkpoint": "checkpoints/gcn.pt", "clip_len": 16}
]
```

- `backend` picks the class from `BACKENDS` in [web/predictor.py](web/predictor.py). For now it can be `mock` or `torch`. `TorchPredictor` is a template you still need to fill in: model loading and preprocessing.
- Every field other than `id`, `name` and `backend` is passed straight to the backend's constructor, for example `checkpoint`, `clip_len` and `input_size`.
- Each model loads the first time it's chosen and then stays cached.
- Class order follows the order of glosses in `tsl_one_s_dataset.json` (184 classes). Every model must use the same order.
- To use a different config file, set `TSL_MODELS=path/to/models.json`.

To add a new backend type, such as ONNX, write a class that has `clip_len` and `predict(frames, top_k)`, then add it to `BACKENDS`.

### How it works

- The browser captures frames from the webcam at about 15 fps. Each frame is centre-cropped to 224×224 and sent as JPEG over the WebSocket `/ws/predict`.
- The server keeps the last `clip_len` frames and calls `predict` every 4 new frames, then sends the top-5 results back.
- Switching models sends `{"type": "set_model", "id": "..."}` over the same WebSocket, without reconnecting.
