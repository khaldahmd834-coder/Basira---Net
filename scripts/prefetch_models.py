"""Download every model once, into models/, so the app runs fully offline.

    python scripts/prefetch_models.py            # download what is missing
    python scripts/prefetch_models.py --check    # only report; exit 1 if something is missing
    python scripts/prefetch_models.py --skip-faces

Copy the whole project folder (including models/) to the exhibition laptop
and start it with `python app.py --offline`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basira import paths  # noqa: E402


def yolo_present() -> bool:
    return paths.yolo_weights_path().exists()


def depth_present() -> bool:
    repo_dir = paths.HF_CACHE_DIR / ("models--" + paths.DEPTH_MODEL_ID.replace("/", "--"))
    snapshots = repo_dir / "snapshots"
    return snapshots.exists() and any(snapshots.iterdir())


def faces_present() -> bool:
    return (paths.insightface_root() / "models" / paths.FACE_MODEL_NAME).exists()


def fetch_yolo() -> None:
    from ultralytics import YOLO

    target = paths.yolo_weights_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    YOLO(str(target))


def fetch_depth() -> None:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    AutoImageProcessor.from_pretrained(paths.DEPTH_MODEL_ID, cache_dir=str(paths.HF_CACHE_DIR))
    AutoModelForDepthEstimation.from_pretrained(paths.DEPTH_MODEL_ID, cache_dir=str(paths.HF_CACHE_DIR))


def fetch_faces() -> None:
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name=paths.FACE_MODEL_NAME, root=str(paths.INSIGHTFACE_DIR),
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report only, download nothing")
    parser.add_argument("--skip-faces", action="store_true", help="ignore the optional face model")
    args = parser.parse_args()

    items = [
        ("YOLO weights", yolo_present, fetch_yolo, True),
        ("Depth model", depth_present, fetch_depth, True),
        ("Face model (optional)", faces_present, fetch_faces, False),
    ]
    missing_required = False
    for name, present, fetch, required in items:
        if not required and args.skip_faces:
            continue
        if present():
            print(f"[ok]      {name}")
            continue
        if args.check:
            print(f"[missing] {name}")
            missing_required |= required
            continue
        print(f"[fetch]   {name} ...", flush=True)
        try:
            fetch()
        except ImportError as exc:
            print(f"[skip]    {name}: library not installed ({exc.name})")
            missing_required |= required
            continue
        except Exception as exc:
            print(f"[error]   {name}: {exc}")
            missing_required |= required
            continue
        ok = present()
        print(f"[{'ok' if ok else 'error'}]      {name}")
        missing_required |= required and not ok

    print(f"\nModels folder: {paths.MODELS_DIR}")
    if missing_required:
        print("Some required models are missing: the app will run, with reduced guidance.")
        return 1
    print("Ready for offline use: python app.py --offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
