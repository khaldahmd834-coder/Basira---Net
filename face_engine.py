"""Offline-first VIP/faculty face recognition registry for Basira-Net."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Default paths are anchored to this file's folder, not the current working
# directory, so the registry is found no matter where the app is started from.
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_KNOWN_DIR = BASE_DIR / "known_faces"
DEFAULT_CACHE_PATH = BASE_DIR / "data" / "known_faces_cache.npz"


def _largest_face(faces: List[Any]) -> Any:
    """Pick the face with the biggest bounding box (the person in the crop)."""
    def area(face: Any) -> float:
        x1, y1, x2, y2 = [float(v) for v in face.bbox[:4]]
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    return max(faces, key=area)


class FaceRegistry:
    """Loads, caches, and matches known face embeddings using InsightFace."""

    def __init__(
        self,
        known_dir: Path | str = DEFAULT_KNOWN_DIR,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        similarity_threshold: float = 0.48,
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
        if self._app is not None:
            self._load_or_build()

    def _init_model(self) -> None:
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(320, 320))
            self._app = app
            logger.info("InsightFace CPU model ready")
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
        if self.cache_path.exists():
            try:
                with np.load(self.cache_path, allow_pickle=False) as data:
                    embs = data["embeddings"].astype(np.float32)
                    names = [str(x) for x in data["names"].tolist()]
                    roles = [str(x) for x in data["roles"].tolist()]
                if len(embs) > 0:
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
        )
        logger.info("Saved %d face embeddings to %s", len(names), self.cache_path)
        return len(names)

    def match_face(self, crop_bgr: np.ndarray) -> Tuple[str, str, float]:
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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Basira-Net Face Registry")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild known_faces_cache.npz")
    args = parser.parse_args()

    registry = FaceRegistry()
    if args.rebuild:
        count = registry.rebuild_cache()
        print(f"Rebuilt face cache: {count} embeddings (status={registry.known_status})")
    else:
        print(f"FaceRegistry status={registry.known_status}")
