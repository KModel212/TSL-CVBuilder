"""Load the gloss list (class labels) from the TSL-ONE-S dataset index.

The order of entries in the JSON file defines the class index, so every model
must be trained with the same ordering.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LABELS_PATH = ROOT / "tsl_one_s_dataset.json"


def load_labels(path: str | os.PathLike | None = None) -> list[str]:
    path = Path(path or os.environ.get("TSL_LABELS") or DEFAULT_LABELS_PATH)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [item["gloss"] for item in data]
