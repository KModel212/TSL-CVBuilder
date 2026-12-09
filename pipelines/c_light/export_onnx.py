"""Export a Pipeline C checkpoint to ONNX and measure ms/clip on this machine's CPU (target < 10 ms).

    python -m pipelines.c_light.export_onnx --checkpoint <root>/checkpoints/<run>/best.pt [--out x.onnx]

Checks that ONNX Runtime gives the same logits as PyTorch, then times both at batch size 1
after warm-up (proposal 3.4). MediaPipe time is not included: report it separately.
The feature settings and labels are stored in the ONNX metadata, so the demo needs no config.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import benchmark_ms, hardware
from .model import build_model

META_KEY = "tsl_c_light"


def load_checkpoint(path: str | Path) -> tuple[torch.nn.Module, dict]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(state["cfg"], state["in_dim"], len(state["labels"]))
    model.load_state_dict(state["model"])
    return model.eval(), state


def export(model: torch.nn.Module, state: dict, out: Path) -> None:
    import onnx

    frames = state["features"]["frames"]
    example = torch.zeros(2, frames, state["in_dim"])  # batch 2: size-1 dims get fixed at 1
    torch.onnx.export(
        model,
        (example,),
        str(out),
        input_names=["x"],
        output_names=["logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=1024)}},
        dynamo=True,
        external_data=False,
    )
    proto = onnx.load(str(out))
    meta = {"features": state["features"], "in_dim": state["in_dim"], "labels": state["labels"],
            "model": state["cfg"].get("model", "cnn1d")}
    entry = proto.metadata_props.add()
    entry.key, entry.value = META_KEY, json.dumps(meta, ensure_ascii=False)
    onnx.save(proto, str(out))


def read_metadata(session) -> dict:
    meta = session.get_modelmeta().custom_metadata_map
    if META_KEY not in meta:
        raise ValueError("ONNX file has no Pipeline C metadata: export it with pipelines.c_light.export_onnx")
    return json.loads(meta[META_KEY])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", help="default: next to the checkpoint, <name>.onnx")
    args = p.parse_args()

    import onnxruntime as ort

    model, state = load_checkpoint(args.checkpoint)
    out = Path(args.out) if args.out else Path(args.checkpoint).with_suffix(".onnx")
    export(model, state, out)

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(4, state["features"]["frames"], state["in_dim"]))
    x = x.astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    got = sess.run(None, {"x": x})[0]
    diff = float(np.abs(ref - got).max())

    one = x[:1]
    one_t = torch.from_numpy(one)
    with torch.no_grad():
        torch_ms = benchmark_ms(lambda: model(one_t))
    ort_ms = benchmark_ms(lambda: sess.run(None, {"x": one}))
    print(f"wrote {out}")
    print(f"max |torch - onnx| = {diff:.2e}")
    print(f"ms/clip (batch 1, mean of 100): torch {torch_ms:.2f}  onnxruntime {ort_ms:.2f}  [{hardware()}]")
    if diff > 1e-3:
        raise SystemExit("ONNX output differs from PyTorch")


if __name__ == "__main__":
    main()
