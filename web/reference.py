"""Reference clips for the tutor view: one dataset video per word, for the user to copy.

Only train-split clips are offered, so validation/test videos are never shown.
TSL-ONE-S videos are MPEG-4 Part 2, which browsers can't play, so each clip is transcoded to
H.264 with ffmpeg once and cached outside the repo (TSL_MODEL_CACHE/reference/).
The videos and these copies are private (AGENTS.md): the server only hands them to a
browser on the same machine (see web/app.py).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from functools import cache
from pathlib import Path

from tsl import config, data
from tsl import mediapipe_holistic as mph

ROOT = Path(__file__).resolve().parent.parent
THAI_NAMES = Path(__file__).resolve().parent / "glosses_th.json"

# Topic code (middle field of the video ID, e.g. 25 in 01_25_0918) -> (English, Thai) name
CATEGORIES: dict[str, tuple[str, str]] = {
    "01": ("Countries", "ประเทศ"),
    "04": ("Places", "สถานที่"),
    "06": ("Numbers", "ตัวเลข"),
    "07": ("Consonants & vowels", "พยัญชนะและสระ"),
    "08": ("Family & people", "ครอบครัวและบุคคล"),
    "13": ("Gender", "เพศ"),
    "25": ("Sports", "กีฬา"),
    "28": ("Food", "อาหาร"),
}
VIDEOS_ENV = "TSL_VIDEOS_DIR"
FFMPEG_ENV = "TSL_FFMPEG"


class ClipError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def videos_dir() -> Path:
    """TSL_VIDEOS_DIR, else TSL_DATA_ROOT/raw if it exists, else ./TSL-ONE-S in the checkout."""
    override = os.environ.get(VIDEOS_ENV)
    if override:
        return Path(override).expanduser()
    try:
        raw = config.raw_dir()
        if raw.is_dir():
            return raw
    except RuntimeError:  # TSL_DATA_ROOT unset
        pass
    return ROOT / "TSL-ONE-S"


def cache_dir() -> Path:
    """Same cache root as the MediaPipe model (TSL_MODEL_CACHE, else ~/.cache/tsl)."""
    return Path(os.environ.get(mph.MODEL_CACHE_ENV, "~/.cache/tsl")).expanduser() / "reference"


def ffmpeg_path() -> str | None:
    return os.environ.get(FFMPEG_ENV) or shutil.which("ffmpeg")


def source_path(video_id: str) -> Path:
    return videos_dir() / f"{video_id}.mp4"


@cache
def thai_names() -> dict[str, str]:
    """Thai display name per dataset gloss (web/glosses_th.json). Display only: the model,
    labels and logits keep the dataset's English glosses."""
    with open(THAI_NAMES, encoding="utf-8") as f:
        return json.load(f)


def categories() -> list[dict]:
    """Word categories in dataset order: {"id", "en", "th"}."""
    return [{"id": k, "en": en, "th": th} for k, (en, th) in sorted(CATEGORIES.items())]


def _category(video_id: str) -> str:
    """Topic code of a clip: the middle field of <signer>_<topic>_<gloss id>."""
    return video_id.split("_")[1]


@cache
def vocabulary() -> tuple[dict, ...]:
    """Every gloss in class order, with its locally available train clips.

    Each entry: {"gloss", "th": Thai name (falls back to the gloss), "category": topic code,
    "order": dataset gloss ID (lesson order within a category), "clips": [video_id, ...],
    "total": train clips in the split}.
    """
    by_gloss: dict[str, list[str]] = {g: [] for g in data.classes()}
    totals = dict.fromkeys(by_gloss, 0)
    first_id: dict[str, str] = {}
    for clip in data.load_split("train"):
        totals[clip.gloss] += 1
        first_id.setdefault(clip.gloss, clip.video_id)
        if source_path(clip.video_id).is_file():
            by_gloss[clip.gloss].append(clip.video_id)
    th = thai_names()
    return tuple(
        {
            "gloss": g,
            "th": th.get(g, g),
            "category": _category(first_id[g]) if g in first_id else "",
            "order": data.gloss_id(first_id[g]) if g in first_id else 0,
            "clips": sorted(ids),
            "total": totals[g],
        }
        for g, ids in by_gloss.items()
    )


@cache
def allowed_ids() -> frozenset[str]:
    return frozenset(v for word in vocabulary() for v in word["clips"])


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(video_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(video_id, threading.Lock())


def transcoded(video_id: str) -> Path:
    """Browser-playable H.264 copy of a train clip, transcoded once and cached."""
    if video_id not in allowed_ids():
        raise ClipError(404, f"No reference clip '{video_id}'")
    src = source_path(video_id)
    if not src.is_file():
        raise ClipError(404, f"Video file not found: {src.name}")
    out = cache_dir() / f"{video_id}.mp4"
    if out.is_file():
        return out
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise ClipError(
            503, "ffmpeg not found: install it (e.g. brew install ffmpeg) or set TSL_FFMPEG"
        )
    with _lock_for(video_id):
        if out.is_file():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".part.mp4")
        os.close(fd)
        try:
            cmd = [
                ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-an",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                "-movflags", "+faststart", tmp,
            ]  # fmt: skip
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0:
                raise ClipError(500, f"ffmpeg failed: {proc.stderr.strip()[-300:]}")
            os.replace(tmp, out)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return out
