"""Offline-first VIP/faculty face recognition for Basira-Net (optional).

Needs `pip install -r requirements-faces.txt`; without it the registry
reports known_status="disabled" and the rest of the app runs normally.

Rebuild the face cache from the command line with:
    python face_engine.py --rebuild        (or: python -m basira.face_engine --rebuild)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import queue
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from basira import paths

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

FaceMatch = Tuple[str, str, float]  # (name, role, similarity)


def _largest_face(faces: List[Any]) -> Any:
    """Pick the face with the biggest bounding box (the person in the crop)."""
    def area(face: Any) -> float:
        x1, y1, x2, y2 = [float(v) for v in face.bbox[:4]]
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    return max(faces, key=area)


def registry_fingerprint(known_dir: Path) -> str:
    """Hash of every reference photo's name, size and modification time.

    Stored inside the cache; when photos or roles.json change, the hash no
    longer matches and the cache is rebuilt automatically on next start.
    Only file metadata is read, so this is cheap.
    """
    digest = hashlib.sha1()
    if known_dir.exists():
        for path in sorted(known_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in IMAGE_EXTENSIONS and path.name != "roles.json":
                continue
            stat = path.stat()
            rel = path.relative_to(known_dir).as_posix()
            digest.update(f"{rel}|{stat.st_size}|{stat.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()


class FaceRegistry:
    """Loads, caches, and matches known face embeddings using InsightFace."""

    def __init__(
        self,
        known_dir: Path | str = paths.KNOWN_FACES_DIR,
        cache_path: Path | str = paths.FACE_CACHE_PATH,
        similarity_threshold: float = 0.48,
        autoload: bool = True,
    ) -> None:
        self.known_dir = Path(known_dir)
        self.cache_path = Path(cache_path)
        self.similarity_threshold = float(similarity_threshold)

        self.known_status: str = "empty"  # "ready" | "empty" | "disabled"
        self._app: Any = None
        self._embeddings: Optional[np.ndarray] = None  # (N, D) L2-normalized
        self._names: List[str] = []
        self._roles: List[str] = []

        self._init_model()
        if self._app is not None and autoload:
            self._load_or_build()

    def _init_model(self) -> None:
        root = paths.insightface_root()
        model_dir = root / "models" / paths.FACE_MODEL_NAME
        if paths.offline_mode() and not model_dir.exists():
            self.known_status = "disabled"
            logger.warning(
                "Offline mode and face model not found at %s; face recognition disabled "
                "(run scripts/prefetch_models.py once with internet)", model_dir
            )
            return
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(
                name=paths.FACE_MODEL_NAME,
                root=str(root),
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(320, 320))
            self._app = app
            logger.info("InsightFace CPU model ready (%s)", root)
        except Exception as exc:
            self._app = None
            self.known_status = "disabled"
            logger.warning("InsightFace unavailable (%s); face recognition disabled", exc)

    def _load_roles(self) -> Dict[str, Dict[str, str]]:
        roles_file = self.known_dir / "roles.json"
        if not roles_file.exists():
            return {}
        try:
            data = json.loads(roles_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", roles_file, exc)
            return {}

    def _load_or_build(self) -> None:
        fingerprint = registry_fingerprint(self.known_dir)
        if self.cache_path.exists():
            try:
                with np.load(self.cache_path, allow_pickle=False) as data:
                    cached_fp = str(data["fingerprint"]) if "fingerprint" in data.files else ""
                    embs = data["embeddings"].astype(np.float32)
                    names = [str(x) for x in data["names"].tolist()]
                    roles = [str(x) for x in data["roles"].tolist()]
                if cached_fp != fingerprint:
                    logger.info("known_faces changed since the cache was built; rebuilding")
                elif len(embs) > 0:
                    self._embeddings = embs
                    self._names = names
                    self._roles = roles
                    self.known_status = "ready"
                    logger.info("Loaded %d cached face embeddings", len(names))
                    return
            except Exception as exc:
                logger.warning("Failed to load face cache (%s); rebuilding", exc)

        self.rebuild_cache()

    def rebuild_cache(self) -> int:
        """Scan known_faces/<person_key>/, compute embeddings, and save .npz cache."""
        if self._app is None:
            self.known_status = "disabled"
            return 0

        if not self.known_dir.exists():
            self.known_status = "empty"
            logger.warning("known_faces directory not found; running with empty registry")
            return 0

        import cv2

        roles_map = self._load_roles()
        embs: List[np.ndarray] = []
        names: List[str] = []
        roles: List[str] = []

        for person_dir in sorted(self.known_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            key = person_dir.name
            meta = roles_map.get(key, {})
            display_name = str(meta.get("name", key.replace("_", " ").title()))
            role_title = str(meta.get("role", ""))

            for img_path in sorted(person_dir.iterdir()):
                if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                faces = self._app.get(img)
                if not faces:
                    logger.warning("No face found in %s; skipped", img_path)
                    continue
                emb = _largest_face(faces).normed_embedding.astype(np.float32)
                embs.append(emb)
                names.append(display_name)
                roles.append(role_title)

        if not embs:
            self._embeddings = None
            self._names = []
            self._roles = []
            self.known_status = "empty"
            logger.warning("No valid faces found in %s; known_status='empty'", self.known_dir)
            return 0

        self._embeddings = np.vstack(embs)
        self._names = names
        self._roles = roles
        self.known_status = "ready"

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.cache_path,
            embeddings=self._embeddings,
            names=np.array(self._names),
            roles=np.array(self._roles),
            fingerprint=np.array(registry_fingerprint(self.known_dir)),
        )
        logger.info("Saved %d face embeddings to %s", len(names), self.cache_path)
        return len(names)

    def match_face(self, crop_bgr: np.ndarray) -> FaceMatch:
        """Match a BGR person crop against known embeddings."""
        if self._app is None or self._embeddings is None or crop_bgr.size == 0:
            return "Unknown", "", 0.0

        faces = self._app.get(crop_bgr)
        if not faces:
            return "Unknown", "", 0.0

        # The crop is padded around one person box; the largest face is that
        # person, not someone partly visible behind them.
        emb = _largest_face(faces).normed_embedding.astype(np.float32)
        sims = self._embeddings @ emb
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= self.similarity_threshold:
            return self._names[best_idx], self._roles[best_idx], round(best_sim, 2)
        return "Unknown", "", round(best_sim, 2)


class FaceWorker:
    """Runs face matching on its own thread so it never stalls the video.

    The pipeline submits person crops without waiting; results are collected
    on later frames with take_results(). The queue is tiny on purpose: when
    the worker is busy, new requests are refused and retried on a later
    frame instead of piling up and arriving late.
    """

    def __init__(self, registry: Any, max_pending: int = 2) -> None:
        self._registry = registry
        self._requests: "queue.Queue[Tuple[int, np.ndarray]]" = queue.Queue(maxsize=max_pending)
        self._results: List[Tuple[int, str, str, float]] = []
        self._results_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="BasiraFaceWorker")
        self._thread.start()

    def submit(self, key: int, crop_bgr: np.ndarray) -> bool:
        """Queue a crop for matching; False when the worker is busy."""
        try:
            self._requests.put_nowait((key, crop_bgr.copy()))
            return True
        except queue.Full:
            return False

    def take_results(self) -> List[Tuple[int, str, str, float]]:
        """Return and clear all results finished since the last call."""
        with self._results_lock:
            done, self._results = self._results, []
        return done

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                key, crop = self._requests.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                name, role, conf = self._registry.match_face(crop)
            except Exception as exc:
                logger.warning("Face matching failed: %s", exc)
                name, role, conf = "Unknown", "", 0.0
            with self._results_lock:
                self._results.append((key, name, role, conf))

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Basira-Net Face Registry")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild known_faces_cache.npz")
    parser.add_argument("--offline", action="store_true", help="Do not download the face model")
    args = parser.parse_args(argv)

    if args.offline:
        paths.enable_offline_mode()

    # autoload=False: with --rebuild, building once is enough.
    registry = FaceRegistry(autoload=not args.rebuild)
    if args.rebuild:
        count = registry.rebuild_cache()
        print(f"Rebuilt face cache: {count} embeddings (status={registry.known_status})")
    else:
        print(f"FaceRegistry status={registry.known_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
