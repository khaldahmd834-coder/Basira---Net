"""Offline-first VIP/faculty face recognition for Basira-Net (optional).

Needs `pip install -r requirements-faces.txt`; without it the registry
reports known_status="disabled" (with the reason) and the app runs normally.

    python face_engine.py --status                     what works, and why not
    python face_engine.py --rebuild                    rebuild the cache from known_faces/
    python face_engine.py --enroll "Dr Ahmed" --image photo.jpg
    python face_engine.py --enroll "Dr Ahmed" --camera 0   (SPACE = capture, Q = done)

Enrolment can also be done from the dashboard (Faces panel).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from basira import paths

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

FaceMatch = Tuple[str, str, float]  # (name, role, similarity)

MAX_NAME_LENGTH = 40
_NAME_OK = re.compile(r"^[\w .'-]+$", re.UNICODE)


class EnrollError(ValueError):
    """Enrolment refused; the message is safe to show the user."""


def person_key(name: Any) -> str:
    """Validate a display name and turn it into a safe folder name.

    Letters of any language, digits, spaces and . ' - _ are allowed; the
    result can never leave known_faces/ (no slashes, no "..").
    """
    if not isinstance(name, str):
        raise EnrollError("name must be text")
    text = " ".join(name.split())
    if not text:
        raise EnrollError("name is empty")
    if len(text) > MAX_NAME_LENGTH:
        raise EnrollError(f"name is longer than {MAX_NAME_LENGTH} characters")
    if not _NAME_OK.match(text) or ".." in text:
        raise EnrollError("name may contain only letters, digits, spaces and . ' - _")
    key = text.replace(" ", "_").strip("._")
    if not key:
        raise EnrollError("name is not usable as a folder name")
    return key


def package_versions() -> Dict[str, str]:
    """Installed versions of the optional face packages ("" = missing)."""
    from importlib import metadata

    out = {}
    for pkg in ("insightface", "onnxruntime"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = ""
    if not out["onnxruntime"]:
        for alt in ("onnxruntime-gpu", "onnxruntime-directml"):
            try:
                out["onnxruntime"] = metadata.version(alt)
                break
            except metadata.PackageNotFoundError:
                pass
    return out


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
        self.reason: str = ""             # why it is not "ready", in plain words
        self._lock = threading.RLock()    # model + embeddings: matching vs enrolment
        self._app: Any = None
        self._embeddings: Optional[np.ndarray] = None  # (N, D) L2-normalized
        self._names: List[str] = []
        self._roles: List[str] = []

        self._init_model()
        if self._app is not None and autoload:
            self._load_or_build()

    def _init_model(self) -> None:
        versions = package_versions()
        missing = [pkg for pkg, ver in versions.items() if not ver]
        if missing:
            self._disable(f"{' and '.join(missing)} not installed: "
                          "pip install -r requirements-faces.txt")
            return
        root = paths.insightface_root()
        model_dir = root / "models" / paths.FACE_MODEL_NAME
        if paths.offline_mode() and not model_dir.exists():
            self._disable(f"offline and the face model is missing ({model_dir}): "
                          "run scripts/prefetch_models.py once with internet")
            return
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(
                name=paths.FACE_MODEL_NAME,
                root=str(root),
                # Only what matching needs: skips age/gender/landmark models.
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(320, 320))
            self._app = app
            logger.info("InsightFace CPU model ready (%s)", root)
        except Exception as exc:
            self._app = None
            self._disable(f"face model failed to load: {type(exc).__name__}: {exc}"[:300])

    def _disable(self, reason: str) -> None:
        self.known_status = "disabled"
        self.reason = reason
        logger.warning("Face recognition disabled: %s", reason)

    @property
    def model_ready(self) -> bool:
        return self._app is not None

    def people(self) -> List[str]:
        with self._lock:
            return sorted(set(self._names))

    def diagnostics(self) -> Dict[str, Any]:
        """Everything needed to see why faces do or do not work."""
        photos = 0
        folders = 0
        if self.known_dir.exists():
            for person_dir in self.known_dir.iterdir():
                if person_dir.is_dir():
                    folders += 1
                    photos += sum(1 for f in person_dir.iterdir()
                                  if f.suffix.lower() in IMAGE_EXTENSIONS)
        return {
            "status": self.known_status,
            "reason": self.reason,
            "packages": package_versions(),
            "model_dir": str(paths.insightface_root() / "models" / paths.FACE_MODEL_NAME),
            "known_faces_dir": str(self.known_dir),
            "person_folders": folders,
            "photos": photos,
            "embeddings": len(self._names),
            "people": self.people(),
            "cache": str(self.cache_path) if self.cache_path.exists() else "",
        }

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
        with self._lock:
            return self._rebuild_cache_locked()

    def _rebuild_cache_locked(self) -> int:
        if self._app is None:
            self.known_status = "disabled"
            return 0

        if not self.known_dir.exists():
            self.known_status = "empty"
            self.reason = "no photos yet: add known_faces/<Name>/ or enrol from the dashboard"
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
            self.reason = f"no usable face found in the photos under {self.known_dir}"
            logger.warning("No valid faces found in %s; known_status='empty'", self.known_dir)
            return 0

        self._embeddings = np.vstack(embs)
        self._names = names
        self._roles = roles
        self.known_status = "ready"
        self.reason = ""
        self._save_cache()
        logger.info("Saved %d face embeddings to %s", len(names), self.cache_path)
        return len(names)

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_name(self.cache_path.stem + ".tmp.npz")
        np.savez(
            tmp,
            embeddings=self._embeddings,
            names=np.array(self._names),
            roles=np.array(self._roles),
            fingerprint=np.array(registry_fingerprint(self.known_dir)),
        )
        tmp.replace(self.cache_path)

    def enroll(self, name: str, image_bgr: np.ndarray, role: str = "") -> Dict[str, Any]:
        """Add one photo of a person: saved to known_faces/<Name>/ and matched at once.

        The image may be a whole frame or a person crop; the largest face is
        used. Raises EnrollError with a readable reason.
        """
        key = person_key(name)
        display = " ".join(name.split())
        if self._app is None:
            raise EnrollError(self.reason or "face recognition is not available")
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            raise EnrollError("no picture to enrol from")
        import cv2

        with self._lock:
            faces = self._app.get(image_bgr)
            if not faces:
                raise EnrollError("no face visible: look at the camera, closer and well lit")
            face = _largest_face(faces)
            emb = face.normed_embedding.astype(np.float32)

            person_dir = self.known_dir / key
            person_dir.mkdir(parents=True, exist_ok=True)
            photo = person_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{len(list(person_dir.iterdir())) + 1}.jpg"
            if not cv2.imwrite(str(photo), image_bgr):
                raise EnrollError("could not save the photo")

            roles_map = self._load_roles()
            if key not in roles_map:
                roles_map[key] = {"name": display, "role": role}
                (self.known_dir / "roles.json").write_text(
                    json.dumps(roles_map, ensure_ascii=False, indent=2), encoding="utf-8")
            meta = roles_map.get(key, {})
            shown = str(meta.get("name", display))
            role_title = str(meta.get("role", role))

            emb_row = emb[None, :]
            self._embeddings = emb_row if self._embeddings is None else np.vstack([self._embeddings, emb_row])
            self._names.append(shown)
            self._roles.append(role_title)
            self.known_status = "ready"
            self.reason = ""
            self._save_cache()
            count = sum(1 for n in self._names if n == shown)
        logger.info("Enrolled %s (%d photo(s)) -> %s", shown, count, photo)
        return {"name": shown, "photos": count, "path": str(photo)}

    def match_face(self, crop_bgr: np.ndarray) -> FaceMatch:
        """Match a BGR person crop against known embeddings."""
        if self._app is None or self._embeddings is None or crop_bgr.size == 0:
            return "Unknown", "", 0.0

        with self._lock:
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


def _capture_from_camera(source: Any) -> List[np.ndarray]:
    """Show the camera; SPACE saves a shot, Q or Esc finishes."""
    import cv2

    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    shots: List[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No picture from the camera.")
                break
            view = frame.copy()
            cv2.putText(view, f"SPACE = capture ({len(shots)} taken)   Q = done", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 229, 168), 2, cv2.LINE_AA)
            cv2.imshow("Basira-Net face enrolment", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                shots.append(frame.copy())
            elif key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return shots


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Basira-Net Face Registry")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the face cache from known_faces/")
    parser.add_argument("--status", action="store_true", help="Show what works and why not")
    parser.add_argument("--enroll", metavar="NAME", help="Add photos of NAME (with --image or --camera)")
    parser.add_argument("--role", default="", help="Title for --enroll, e.g. Dr.")
    parser.add_argument("--image", action="append", default=[], metavar="PATH",
                        help="photo file for --enroll (repeatable)")
    parser.add_argument("--camera", metavar="SOURCE", help="take --enroll photos with this camera")
    parser.add_argument("--offline", action="store_true", help="Do not download the face model")
    args = parser.parse_args(argv)

    if args.offline:
        paths.enable_offline_mode()

    # autoload=False with --rebuild: building once is enough.
    registry = FaceRegistry(autoload=not args.rebuild)

    if args.enroll:
        try:
            person_key(args.enroll)
        except EnrollError as exc:
            parser.error(f"--enroll: {exc}")
        import cv2

        images = []
        for path in args.image:
            img = cv2.imread(path)
            if img is None:
                print(f"Cannot read {path}")
            else:
                images.append(img)
        if args.camera is not None:
            images += _capture_from_camera(args.camera)
        if not images:
            parser.error("--enroll needs --image PATH or --camera SOURCE")
        added = 0
        for img in images:
            try:
                result = registry.enroll(args.enroll, img, role=args.role)
                added += 1
                print(f"Added photo for {result['name']} ({result['photos']} total): {result['path']}")
            except EnrollError as exc:
                print(f"Skipped one photo: {exc}")
        print(f"Enrolled {added} of {len(images)} photo(s).")
        return 0 if added else 1

    if args.rebuild:
        count = registry.rebuild_cache()
        print(f"Rebuilt face cache: {count} embeddings (status={registry.known_status})")
        if registry.reason:
            print(f"Reason: {registry.reason}")
        return 0

    diag = registry.diagnostics()
    print(f"Face recognition: {diag['status']}")
    if diag["reason"]:
        print(f"  Why:            {diag['reason']}")
    for pkg, ver in diag["packages"].items():
        print(f"  {pkg + ':':16}{ver or 'NOT INSTALLED'}")
    print(f"  Model folder:   {diag['model_dir']}")
    print(f"  Photos:         {diag['photos']} in {diag['person_folders']} folder(s) under {diag['known_faces_dir']}")
    print(f"  Known people:   {', '.join(diag['people']) or '-'} ({diag['embeddings']} embeddings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
