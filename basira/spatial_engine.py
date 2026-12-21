"""Real-time spatial perception engine for Basira-Net.

Combines YOLOv8n object tracking, Depth-Anything-V2-Small monocular depth
estimation, reference-height metric calibration, per-track approach velocity,
and horizontal FOV polar angle projection.

Standalone window (no web UI):  python -m basira.spatial_engine
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from basira import paths, rules

try:
    import supervision as sv

    _BOX_ANNOTATOR = sv.BoxAnnotator(thickness=2)
    _LABEL_ANNOTATOR = sv.LabelAnnotator(text_scale=0.5, text_padding=5)
    _HAS_SUPERVISION = True
except Exception:
    sv = None  # type: ignore[assignment]
    _BOX_ANNOTATOR = None
    _LABEL_ANNOTATOR = None
    _HAS_SUPERVISION = False

logger = logging.getLogger(__name__)

# Per-track history (smoothing, velocity, face cache) is forgotten once a
# track has not been seen for this long, so memory does not grow forever.
TRACK_RETENTION_S = 5.0

# 2-point linear distance calibration anchors: (pre_scaled_m, real_distance_m)
# An uncalibrated estimate of 1.00 m maps to 0.50 m real and 2.00 m maps to
# 1.50 m real. Above 1.00 m this is "estimate - 0.50 m"; below it the estimate
# is scaled down proportionally towards 0 (see _estimate_distance_m).
# KNOWN ISSUE: measured on the exhibition camera, a person at 1 m reads
# ~1.8 m and at 2 m reads ~3.0 m. See docs/ENGINEERING_REPORT.md (R1).
CALIBRATION_ANCHOR_NEAR: Tuple[float, float] = (1.00, 0.50)
CALIBRATION_ANCHOR_FAR: Tuple[float, float] = (2.00, 1.50)

# Approximate real-world heights (meters) for common COCO classes used to
# calibrate relative monocular depth into metric distances.
REFERENCE_HEIGHTS_M: Dict[str, float] = {
    "person": 1.70,
    "bicycle": 1.05,
    "car": 1.50,
    "motorcycle": 1.15,
    "bus": 3.00,
    "truck": 3.20,
    "chair": 0.85,
    "couch": 0.85,
    "dining table": 0.75,
    "bed": 0.60,
    "tv": 0.60,
    "laptop": 0.25,
    "bottle": 0.25,
    "cell phone": 0.15,
    "dog": 0.55,
    "cat": 0.30,
    "potted plant": 0.60,
    "stop sign": 0.75,
}

# Backward-compatible re-export (older code imported it from here).
classify_sector = rules.classify_sector


@dataclass
class SpatialDetection:
    """Structured spatial state for a single tracked object."""

    track_id: int  # negative = tracker has not confirmed this object yet
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    distance_m: float
    velocity_mps: float  # delta_d / delta_t (negative = approaching)
    angle_deg: float  # -fov/2 (left) to +fov/2 (right)
    sector: str = "center"
    motion_intent: str = "STEADY"
    threat: str = "low"  # "high" | "near" | "low" (see rules.threat_level)
    person_name: str = ""
    person_role: str = ""
    face_confidence: float = 0.0


@dataclass
class SpatialResult:
    """Output of SpatialEngine.process_frame()."""

    detections: List[SpatialDetection]
    depth_heatmap: np.ndarray
    metrics: Dict[str, Any]


class SpatialEngine:
    """Per-frame object tracking, metric depth calibration, and kinematics."""

    def __init__(
        self,
        yolo_model_path: Optional[str] = None,
        depth_model_id: str = paths.DEPTH_MODEL_ID,
        fov_deg: float = rules.FOV_DEG,
        conf_threshold: float = 0.35,
        imgsz: int = 320,
        depth_stride: int = 3,
        depth_input_size: Tuple[int, int] = (256, 256),
        cpu_threads: int = 6,
        history_len: int = 8,
        default_depth_scale: float = 2.5,
        cal_anchor_near: Tuple[float, float] = CALIBRATION_ANCHOR_NEAR,
        cal_anchor_far: Tuple[float, float] = CALIBRATION_ANCHOR_FAR,
        ema_alpha: float = 0.30,
        max_face_dist_m: float = 3.5,
        face_interval_s: float = 1.5,
        face_registry: Optional[Any] = None,
        enable_faces: bool = True,
        device: Optional[str] = None,
        load_models: bool = True,
    ) -> None:
        """Build the engine.

        load_models=False skips YOLO and the depth model (no detections,
        geometric depth fallback); used by the tests and for UI dry runs.
        """
        self.fov_deg = float(fov_deg)
        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        self.depth_stride = max(1, int(depth_stride))
        self.depth_input_size = (int(depth_input_size[0]), int(depth_input_size[1]))
        self.cpu_threads = max(1, int(cpu_threads))
        self.history_len = max(2, int(history_len))
        self._depth_scale = float(default_depth_scale)
        x1, y1 = cal_anchor_near
        x2, y2 = cal_anchor_far
        self._cal_near_x = float(x1)
        self._cal_near_y = float(y1)
        self.cal_a = (y2 - y1) / max(1e-6, (x2 - x1))
        self.cal_b = y1 - self.cal_a * x1
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))

        self._track_history: Dict[int, Deque[Tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=self.history_len)
        )
        self._ema_distances: Dict[int, float] = {}
        self._last_seen: Dict[int, float] = {}
        self.max_face_dist_m = float(max_face_dist_m)
        self.face_interval_s = float(face_interval_s)
        self._face_cache: Dict[int, Tuple[float, str, str, float]] = {}
        self._face_pending: Set[int] = set()
        self._proc_timestamps: Deque[float] = deque(maxlen=30)
        self._frame_count: int = 0
        self._cached_depth_norm: Optional[np.ndarray] = None
        self._cached_depth_heatmap: Optional[np.ndarray] = None
        self._last_detections: List[SpatialDetection] = []
        # Set from another thread (camera switch); consumed at the start of
        # the next process_frame() call on the pipeline thread.
        self._reset_requested = False
        self._tracker_needs_reset = False

        self._face_registry = face_registry
        if self._face_registry is None and enable_faces:
            try:
                from basira.face_engine import FaceRegistry

                self._face_registry = FaceRegistry()
            except Exception as exc:
                logger.warning("Face registry unavailable: %s", exc)
                self._face_registry = None
        self._face_worker: Optional[Any] = None
        if self._face_registry is not None and getattr(
            self._face_registry, "known_status", "disabled"
        ) == "ready":
            from basira.face_engine import FaceWorker

            self._face_worker = FaceWorker(self._face_registry)

        self._device = "cpu"
        self._yolo: Any = None
        self._depth_processor: Any = None
        self._depth_model: Any = None
        if load_models:
            self._configure_cpu_threads(self.cpu_threads)
            self._device = self._resolve_device(device)
            self._yolo = self._load_yolo(yolo_model_path)
            self._depth_processor, self._depth_model = self._load_depth_model(
                depth_model_id
            )

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _configure_cpu_threads(num_threads: int) -> None:
        try:
            import torch

            torch.set_num_threads(num_threads)
            try:
                torch.set_num_interop_threads(max(1, num_threads // 2))
            except RuntimeError:
                pass
        except Exception:
            pass

    @staticmethod
    def _resolve_device(device: Optional[str]) -> str:
        if device:
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @staticmethod
    def _load_yolo(model_path: Optional[str]) -> Any:
        weights = paths.yolo_weights_path() if model_path is None else Path(model_path)
        if paths.offline_mode() and not weights.exists():
            logger.warning(
                "Offline mode and YOLO weights not found at %s; running without detections "
                "(run scripts/prefetch_models.py once with internet)", weights
            )
            return None
        try:
            from ultralytics import YOLO

            weights.parent.mkdir(parents=True, exist_ok=True)
            model = YOLO(str(weights))
            logger.info("Loaded YOLO model: %s", weights)
            return model
        except Exception as exc:
            logger.warning("YOLO unavailable (%s); running without detections", exc)
            return None

    def _load_depth_model(self, model_id: str) -> Tuple[Any, Any]:
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            kwargs = {
                "cache_dir": str(paths.HF_CACHE_DIR),
                "local_files_only": paths.offline_mode(),
            }
            processor = AutoImageProcessor.from_pretrained(model_id, **kwargs)
            model = AutoModelForDepthEstimation.from_pretrained(model_id, **kwargs)
            model.to(self._device)
            model.eval()
            logger.info("Loaded depth model %s on %s", model_id, self._device)
            return processor, model
        except Exception as exc:
            logger.warning(
                "Depth model '%s' unavailable (%s); using geometric fallback",
                model_id,
                exc,
            )
            return None, None

    def status(self) -> Dict[str, str]:
        """What actually loaded, for the dashboard's health chips."""
        faces = "disabled"
        if self._face_registry is not None:
            faces = str(getattr(self._face_registry, "known_status", "disabled"))
        return {
            "detector": "ready" if self._yolo is not None else "unavailable",
            "depth": "ready" if self._depth_model is not None else "fallback",
            "faces": faces,
            "device": self._device,
        }

    def reset_tracking(self) -> None:
        """Forget all tracks (call after switching camera). Thread-safe."""
        self._reset_requested = True

    def stop(self) -> None:
        if self._face_worker is not None:
            self._face_worker.stop()

    # -------------------------------------------------------------- per frame

    def _apply_pending_reset(self) -> None:
        if not self._reset_requested:
            return
        self._reset_requested = False
        self._track_history.clear()
        self._ema_distances.clear()
        self._last_seen.clear()
        self._face_cache.clear()
        self._face_pending.clear()
        self._cached_depth_norm = None
        self._cached_depth_heatmap = None
        self._last_detections = []
        # Track ids from the old camera must not continue on the new one.
        self._tracker_needs_reset = True

    def _collect_face_results(self, now: float) -> None:
        if self._face_worker is None:
            return
        for track_id, name, role, conf in self._face_worker.take_results():
            self._face_pending.discard(track_id)
            if track_id in self._last_seen:  # ignore tracks already forgotten
                self._face_cache[track_id] = (now, name, role, conf)

    def process_frame(
        self, frame: np.ndarray, timestamp: Optional[float] = None
    ) -> SpatialResult:
        """Run tracking, depth estimation, metric calibration, and kinematics."""
        t_start = time.perf_counter()
        now = float(timestamp) if timestamp is not None else t_start
        h, w = frame.shape[:2]

        self._apply_pending_reset()
        self._collect_face_results(now)

        run_depth = (
            self._cached_depth_norm is None
            or self._frame_count % self.depth_stride == 0
        )
        if run_depth:
            depth_norm = self._estimate_normalized_depth(frame)
            depth_heatmap = self._colorize_depth(depth_norm, (w, h))
            self._cached_depth_norm = depth_norm
            self._cached_depth_heatmap = depth_heatmap
        else:
            depth_norm = self._cached_depth_norm
            depth_heatmap = self._cached_depth_heatmap
            if depth_norm.shape[:2] != (h, w):
                depth_norm = cv2.resize(depth_norm, (w, h), interpolation=cv2.INTER_LINEAR)
                depth_heatmap = self._colorize_depth(depth_norm, (w, h))
                self._cached_depth_norm = depth_norm
                self._cached_depth_heatmap = depth_heatmap

        self._frame_count += 1

        raw_tracks = self._run_tracking(frame)
        self._update_depth_scale(raw_tracks, depth_norm, w)

        detections: List[SpatialDetection] = []
        for track in raw_tracks:
            x1, y1, x2, y2 = track["bbox"]
            track_id = track["track_id"]
            label = track["label"]
            # Negative ids mean the tracker has not assigned a real id yet;
            # such boxes get no smoothing/velocity history, otherwise
            # different objects would share it from frame to frame.
            is_tracked = track_id >= 0

            raw_distance_m = self._estimate_distance_m(
                label=label,
                bbox=(x1, y1, x2, y2),
                depth_norm=depth_norm,
                frame_width=w,
            )
            if is_tracked:
                self._last_seen[track_id] = now
                distance_m = self._smooth_distance(track_id, raw_distance_m)
                velocity_mps = self._compute_velocity_mps(track_id, now, distance_m)
                person_name, person_role, face_conf = self._recognize_person(
                    frame, track_id, label, (x1, y1, x2, y2), distance_m, now
                )
            else:
                distance_m = raw_distance_m
                velocity_mps = 0.0
                person_name, person_role, face_conf = "", "", 0.0

            angle_deg = self._project_angle_deg(x1, x2, w)
            sector = rules.classify_sector(angle_deg)

            detections.append(
                SpatialDetection(
                    track_id=track_id,
                    label=label,
                    confidence=track["confidence"],
                    bbox=(x1, y1, x2, y2),
                    distance_m=distance_m,
                    velocity_mps=velocity_mps,
                    angle_deg=angle_deg,
                    sector=sector,
                    motion_intent=rules.motion_intent(velocity_mps),
                    threat=rules.threat_level(sector, distance_m, velocity_mps),
                    person_name=person_name,
                    person_role=person_role,
                    face_confidence=face_conf,
                )
            )
        self._last_detections = detections
        self._prune_stale_tracks(now)

        t_end = time.perf_counter()
        inference_ms = (t_end - t_start) * 1000.0
        self._proc_timestamps.append(t_end)
        proc_fps = 0.0
        if len(self._proc_timestamps) >= 2:
            elapsed = self._proc_timestamps[-1] - self._proc_timestamps[0]
            if elapsed > 0.0:
                proc_fps = (len(self._proc_timestamps) - 1) / elapsed

        metrics = {
            "inference_ms": round(inference_ms, 2),
            "proc_fps": round(proc_fps, 1),
            "active_tracks": len(detections),
        }
        return SpatialResult(
            detections=detections,
            depth_heatmap=depth_heatmap,
            metrics=metrics,
        )

    def _run_tracking(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if self._yolo is None:
            return []

        import torch

        # persist=False re-creates the tracker, so ids restart after a
        # camera switch instead of continuing from the old scene.
        persist = not self._tracker_needs_reset
        self._tracker_needs_reset = False
        with torch.inference_mode():
            results = self._yolo.track(
                frame,
                persist=persist,
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                verbose=False,
            )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        names = results[0].names or {}
        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy().astype(int)
        # Before the tracker confirms a track it returns no ids. Use negative
        # placeholders so these boxes never share history with real tracks.
        id_list = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else [-(i + 1) for i in range(len(xyxy_list))]
        )

        tracks: List[Dict[str, Any]] = []
        for xyxy, conf, cls_id, track_id in zip(xyxy_list, conf_list, cls_list, id_list):
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            aspect = bw / bh
            if bw < 18 or bh < 18 or aspect < 0.15 or aspect > 6.5:
                continue
            tracks.append(
                {
                    "track_id": int(track_id),
                    "label": str(names.get(int(cls_id), f"class_{cls_id}")),
                    "confidence": float(conf),
                    "bbox": (x1, y1, x2, y2),
                }
            )
        return tracks

    def _estimate_normalized_depth(self, frame: np.ndarray) -> np.ndarray:
        """Return a [0, 1] relative inverse-depth map (1.0 = closest)."""
        h, w = frame.shape[:2]
        if self._depth_model is None or self._depth_processor is None:
            # Offline fallback: vertical ground-plane gradient
            grad = np.linspace(0.15, 0.95, h, dtype=np.float32)[:, None]
            return np.repeat(grad, w, axis=1)

        import torch
        from PIL import Image

        resized_bgr = cv2.resize(
            frame, self.depth_input_size, interpolation=cv2.INTER_AREA
        )
        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self._depth_processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self._depth_model(**inputs)
            predicted_depth = outputs.predicted_depth

        depth_resized = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth_np = depth_resized.cpu().numpy().astype(np.float32)
        d_min = float(np.min(depth_np))
        d_max = float(np.max(depth_np))
        if d_max - d_min < 1e-6:
            return np.full((h, w), 0.5, dtype=np.float32)
        return (depth_np - d_min) / (d_max - d_min)

    @staticmethod
    def _colorize_depth(
        depth_norm: np.ndarray, target_size: Tuple[int, int]
    ) -> np.ndarray:
        w, h = target_size
        depth_u8 = np.clip(depth_norm * 255.0, 0, 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
        if heatmap.shape[1] != w or heatmap.shape[0] != h:
            heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        return heatmap

    def _focal_length_px(self, frame_width: int) -> float:
        half_fov_rad = math.radians(self.fov_deg / 2.0)
        return (frame_width / 2.0) / max(math.tan(half_fov_rad), 1e-4)

    def _update_depth_scale(
        self,
        tracks: List[Dict[str, Any]],
        depth_norm: np.ndarray,
        frame_width: int,
    ) -> None:
        """Calibrate depth_scale = distance_m * depth_norm using known object heights."""
        focal_px = self._focal_length_px(frame_width)
        scale_samples: List[float] = []

        for track in tracks:
            label = track["label"]
            real_h = REFERENCE_HEIGHTS_M.get(label)
            if real_h is None:
                continue

            x1, y1, x2, y2 = track["bbox"]
            box_h = max(1, y2 - y1)
            d_ref = (real_h * focal_px) / box_h
            roi_depth = self._roi_median_depth(depth_norm, (x1, y1, x2, y2))
            if roi_depth > 0.05:
                scale_samples.append(d_ref * roi_depth)

        if scale_samples:
            median_scale = float(np.median(scale_samples))
            # Smoothly adapt scale to avoid frame-to-frame jitter
            self._depth_scale = 0.7 * self._depth_scale + 0.3 * median_scale

    @staticmethod
    def _roi_median_depth(
        depth_norm: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> float:
        h, w = depth_norm.shape[:2]
        x1 = max(0, min(w - 1, bbox[0]))
        y1 = max(0, min(h - 1, bbox[1]))
        x2 = max(x1 + 1, min(w, bbox[2]))
        y2 = max(y1 + 1, min(h, bbox[3]))
        roi = depth_norm[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.5
        return float(np.median(roi))

    def _estimate_distance_m(
        self,
        label: str,
        bbox: Tuple[int, int, int, int],
        depth_norm: np.ndarray,
        frame_width: int,
    ) -> float:
        roi_depth = max(0.05, self._roi_median_depth(depth_norm, bbox))
        depth_dist = self._depth_scale / roi_depth

        real_h = REFERENCE_HEIGHTS_M.get(label)
        if real_h is not None:
            box_h = max(1, bbox[3] - bbox[1])
            pinhole_dist = (real_h * self._focal_length_px(frame_width)) / box_h
            distance_m = 0.6 * depth_dist + 0.4 * pinhole_dist
        else:
            distance_m = depth_dist

        if distance_m <= self._cal_near_x:
            # Gentle proportional lower segment from (0, 0) to (near_x, near_y)
            calibrated = distance_m * (self._cal_near_y / max(1e-6, self._cal_near_x))
        else:
            calibrated = self.cal_a * distance_m + self.cal_b
        return round(float(np.clip(calibrated, 0.10, 50.0)), 2)

    def _prune_stale_tracks(self, now: float) -> None:
        """Forget smoothing, velocity and face data of tracks that are gone."""
        cutoff = now - TRACK_RETENTION_S
        stale = [tid for tid, seen in self._last_seen.items() if seen < cutoff]
        for tid in stale:
            self._last_seen.pop(tid, None)
            self._track_history.pop(tid, None)
            self._ema_distances.pop(tid, None)
            self._face_cache.pop(tid, None)
            self._face_pending.discard(tid)

    def _smooth_distance(self, track_id: int, raw_distance_m: float) -> float:
        """Apply per-track EMA smoothing to suppress frame-to-frame depth jitter."""
        prev = self._ema_distances.get(track_id)
        if prev is None:
            smoothed = raw_distance_m
        else:
            smoothed = self.ema_alpha * raw_distance_m + (1.0 - self.ema_alpha) * prev
        self._ema_distances[track_id] = smoothed
        return round(smoothed, 2)

    def _compute_velocity_mps(
        self, track_id: int, timestamp: float, distance_m: float
    ) -> float:
        history = self._track_history[track_id]
        history.append((timestamp, distance_m))
        if len(history) < 2:
            return 0.0

        t_prev, d_prev = history[0]
        dt = timestamp - t_prev
        if dt <= 1e-3:
            return 0.0
        vel = (distance_m - d_prev) / dt
        if abs(vel) < 0.08:
            return 0.0
        return round(vel, 2)

    def _recognize_person(
        self,
        frame: np.ndarray,
        track_id: int,
        label: str,
        bbox: Tuple[int, int, int, int],
        distance_m: float,
        now: float,
    ) -> Tuple[str, str, float]:
        """Return the last known face match; queue a fresh one when due.

        Never blocks: matching happens on the FaceWorker thread and its
        answer is picked up on a later frame.
        """
        if (
            label != "person"
            or self._face_worker is None
            or distance_m > self.max_face_dist_m
        ):
            return "", "", 0.0

        cached = self._face_cache.get(track_id)
        fresh = cached is not None and (now - cached[0]) < self.face_interval_s
        if not fresh and track_id not in self._face_pending:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = bbox
            pad_x = int((x2 - x1) * 0.15)
            pad_y = int((y2 - y1) * 0.15)
            crop = frame[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]
            if crop.size > 0 and self._face_worker.submit(track_id, crop):
                self._face_pending.add(track_id)

        if cached is not None:
            return cached[1], cached[2], cached[3]
        return "", "", 0.0

    def describe_scene(
        self, detections: Optional[List[SpatialDetection]] = None
    ) -> Dict[str, Any]:
        """Return structured sector/object summary and concise English narration."""
        dets = self._last_detections if detections is None else detections
        counts_by_label: Dict[str, int] = defaultdict(int)
        sectors: Dict[str, int] = {"left": 0, "center": 0, "right": 0}

        for d in dets:
            counts_by_label[d.label] += 1
            sectors[d.sector] = sectors.get(d.sector, 0) + 1

        hazards = {
            side: [
                d for d in dets
                if d.sector == side and rules.is_path_hazard(d.sector, d.distance_m, d.velocity_mps)
            ]
            for side in ("left", "center", "right")
        }

        forward_clear = not any(hazards.values())
        if hazards["center"]:
            path_status = "OBSTACLE AHEAD"
        elif hazards["left"] and hazards["right"]:
            path_status = "NEARBY OBSTACLE"
        elif hazards["left"]:
            path_status = "OBSTACLE LEFT"
        elif hazards["right"]:
            path_status = "OBSTACLE RIGHT"
        else:
            path_status = "PATH CLEAR"

        # Same choice as the spoken alert (rules.pick_priority); when nothing
        # is within alert range, fall back to the nearest object.
        priority_det: Optional[SpatialDetection] = rules.pick_priority(dets)
        if priority_det is None and dets:
            priority_det = min(dets, key=lambda d: d.distance_m)

        if not dets or priority_det is None:
            summary = "Path clear. No objects detected."
        else:
            items = ", ".join(f"{cnt} {lbl}" for lbl, cnt in counts_by_label.items())
            dist_str = rules.spoken_distance(priority_det.distance_m)
            loc = rules.location_phrase(priority_det.sector)
            target_desc = rules.subject_name(
                priority_det.label, priority_det.person_name, priority_det.person_role
            )
            lead = {
                "PATH CLEAR": f"Path clear. {len(dets)} detected: {items}. Most important:",
                "OBSTACLE AHEAD": "Obstacle ahead.",
                "OBSTACLE LEFT": "Obstacle on the left.",
                "OBSTACLE RIGHT": "Obstacle on the right.",
            }.get(path_status, "Nearby obstacle.")
            summary = f"{lead} {target_desc} {loc} at {dist_str}."

        return {
            "total_objects": len(dets),
            "counts_by_label": dict(counts_by_label),
            "sectors": sectors,
            "forward_path_clear": forward_clear,
            "path_status": path_status,
            "priority_target": (
                {
                    "track_id": priority_det.track_id,
                    "label": priority_det.label,
                    "distance_m": priority_det.distance_m,
                    "velocity_mps": priority_det.velocity_mps,
                    "angle_deg": priority_det.angle_deg,
                    "sector": priority_det.sector,
                }
                if priority_det is not None
                else None
            ),
            "summary": summary,
        }

    def _project_angle_deg(self, x1: int, x2: int, frame_width: int) -> float:
        cx = (x1 + x2) / 2.0
        norm_x = (cx / max(1, frame_width)) - 0.5
        half_fov = self.fov_deg / 2.0
        angle = norm_x * self.fov_deg
        return round(float(np.clip(angle, -half_fov, half_fov)), 1)


def _overlay_subject(det: SpatialDetection) -> str:
    """Name shown on the video overlay.

    OpenCV's built-in fonts only draw ASCII, so a name or role written in
    Arabic would come out as "???". In that case show the object label; the
    dashboard (HTML) still shows the full name.
    """
    if det.person_name and det.person_name != "Unknown":
        text = f"{det.person_role} {det.person_name}".strip()
        if text.isascii():
            return text
        return f"{det.label} (known)"
    return det.label


_THREAT_BGR = {"high": (109, 77, 255), "near": (67, 159, 255), "low": (168, 229, 0)}


def draw_debug_overlay(frame: np.ndarray, result: SpatialResult) -> np.ndarray:
    """Draw tracked bounding boxes with supervision (or OpenCV fallback)."""
    annotated = frame.copy()
    if not result.detections:
        return annotated

    if _HAS_SUPERVISION and sv is not None and _BOX_ANNOTATOR is not None and _LABEL_ANNOTATOR is not None:
        xyxy = np.array([d.bbox for d in result.detections], dtype=np.float32)
        class_ids = np.zeros(len(result.detections), dtype=int)
        tracker_ids = np.array([d.track_id for d in result.detections], dtype=int)
        labels = [
            f"ID:{d.track_id} {_overlay_subject(d)}"
            f" | {d.distance_m:.2f}m | {d.angle_deg:+.1f}deg | {d.velocity_mps:+.2f}m/s"
            for d in result.detections
        ]
        sv_dets = sv.Detections(xyxy=xyxy, class_id=class_ids, tracker_id=tracker_ids)
        annotated = _BOX_ANNOTATOR.annotate(scene=annotated, detections=sv_dets)
        annotated = _LABEL_ANNOTATOR.annotate(scene=annotated, detections=sv_dets, labels=labels)
        return annotated

    h, w = annotated.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 1

    for det in result.detections:
        x1, y1, x2, y2 = det.bbox
        color = _THREAT_BGR.get(det.threat, _THREAT_BGR["low"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        header = (
            f"ID:{det.track_id} {_overlay_subject(det)} | "
            f"{det.distance_m:.2f}m | {det.angle_deg:+.1f}deg | "
            f"{det.velocity_mps:+.2f}m/s"
        )
        (tw, th), baseline = cv2.getTextSize(header, font, scale, thickness)
        pad_x, pad_y = 6, 4
        pill_x1 = max(0, x1)
        pill_y2 = max(th + pad_y * 2 + baseline, y1 - 2)
        pill_y1 = max(0, pill_y2 - th - pad_y * 2 - baseline)
        pill_x2 = min(w, pill_x1 + tw + pad_x * 2)

        roi = annotated[pill_y1:pill_y2, pill_x1:pill_x2]
        if roi.size > 0:
            dark = np.full_like(roi, (12, 16, 24))
            cv2.addWeighted(dark, 0.72, roi, 0.28, 0, roi)

        cv2.putText(
            annotated,
            header,
            (pill_x1 + pad_x, pill_y2 - pad_y - baseline),
            font,
            scale,
            (245, 250, 255),
            thickness,
            cv2.LINE_AA,
        )

    return annotated


def main() -> None:
    from basira.camera_stream import VideoStream

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    stream = VideoStream(sources=[0, 1], width=1280, height=720, target_fps=60).start()
    engine = SpatialEngine()
    show_depth = True

    try:
        while True:
            ok, frame = stream.read()
            if not ok or frame is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
                continue

            result = engine.process_frame(frame)
            print(
                f"inference_ms={result.metrics['inference_ms']:.1f} "
                f"tracks={result.metrics['active_tracks']}",
                end="\r",
            )

            debug_frame = draw_debug_overlay(frame, result)
            if show_depth:
                combined = np.hstack([debug_frame, result.depth_heatmap])
                display = cv2.resize(combined, (1280, 360))
            else:
                display = debug_frame

            cv2.imshow("Basira-Net | Spatial Engine ([D] Depth, [S] Cam, [Q] Quit)", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                stream.toggle_source()
                engine.reset_tracking()
            if key in (ord("d"), ord("D")):
                show_depth = not show_depth
    finally:
        print()
        engine.stop()
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
