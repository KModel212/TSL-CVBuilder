"""Class labels for the demo: the same order as training and logits (tsl.data.classes())."""

from __future__ import annotations

from tsl import data


def load_labels() -> list[str]:
    return list(data.classes())
