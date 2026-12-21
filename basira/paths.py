"""Project-anchored paths and the offline switch.

Every file the app reads or writes is located relative to the project folder,
never the current working directory, so `python app.py` behaves the same no
matter where it is started from. Model weights live under `models/` so the
whole folder can be copied to the exhibition laptop ready to run offline.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

WEB_DIR = PROJECT_ROOT / "web"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
HF_CACHE_DIR = MODELS_DIR / "hf"
INSIGHTFACE_DIR = MODELS_DIR / "insightface"
KNOWN_FACES_DIR = PROJECT_ROOT / "known_faces"
FACE_CACHE_PATH = DATA_DIR / "known_faces_cache.npz"

YOLO_WEIGHTS_NAME = "yolov8n.pt"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
FACE_MODEL_NAME = "buffalo_l"

_TRUE = {"1", "true", "yes", "on"}


def yolo_weights_path() -> Path:
    """Where the YOLO weights are (or will be downloaded to).

    Older setups kept `yolov8n.pt` in the project root; it is still used if
    present so nothing has to be downloaded again.
    """
    legacy = PROJECT_ROOT / YOLO_WEIGHTS_NAME
    if legacy.exists():
        return legacy
    return MODELS_DIR / YOLO_WEIGHTS_NAME


def insightface_root() -> Path:
    """Folder InsightFace loads `models/buffalo_l` from.

    Prefers the project copy; falls back to InsightFace's own default
    (~/.insightface) when the model was downloaded there before.
    """
    home_root = Path.home() / ".insightface"
    if (INSIGHTFACE_DIR / "models" / FACE_MODEL_NAME).exists():
        return INSIGHTFACE_DIR
    if (home_root / "models" / FACE_MODEL_NAME).exists():
        return home_root
    return INSIGHTFACE_DIR


def offline_mode() -> bool:
    """True when the app must not touch the network (BASIRA_OFFLINE=1)."""
    return os.environ.get("BASIRA_OFFLINE", "").strip().lower() in _TRUE


def enable_offline_mode() -> None:
    """Forbid all model downloads for this process (and its libraries)."""
    os.environ["BASIRA_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
