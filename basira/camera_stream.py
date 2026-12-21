"""Thread-safe 720p video capture with hot-swappable sources.

Run a standalone preview with:  python -m basira.camera_stream
"""

from __future__ import annotations

from collections import deque
import logging
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

SourceType = Union[int, str]

logger = logging.getLogger(__name__)

# How long opening or reading a network stream may block (milliseconds).
NETWORK_TIMEOUT_MS = 5000


def default_source_label(source: SourceType) -> str:
    """Return a human-readable label for a camera index or stream URL."""
    if isinstance(source, int):
        if source == 0:
            return "Laptop Cam (0)"
        if source == 1:
            return "Phone / External Cam (1)"
        return f"External Cam ({source})"

    text = str(source)
    if len(text) > 40:
        text = f"{text[:37]}..."
    return f"Stream ({text})"


def _normalize_sources(
    source: Optional[SourceType],
    sources: Optional[Sequence[SourceType]],
) -> List[SourceType]:
    """Build an ordered, deduplicated list of candidate video sources."""
    ordered: List[SourceType] = []
    if source is not None:
        ordered.append(source)
    if sources is not None:
        for item in sources:
            if item not in ordered:
                ordered.append(item)
    if not ordered:
        ordered = [0, 1]
    return ordered


class VideoStream(threading.Thread):
    """Background-threaded, thread-safe camera reader with hot-swap support.

    Continuously grabs the latest frame from the active capture device.
    Every new frame gets a sequence number, so consumers can wait for a frame
    they have not processed yet (read_latest) instead of re-processing the
    same picture.
    """

    def __init__(
        self,
        source: Optional[SourceType] = None,
        sources: Optional[Sequence[SourceType]] = None,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 60,
        fps_window: int = 30,
        labels: Optional[Dict[SourceType, str]] = None,
        require_source: bool = True,
    ) -> None:
        """Open the first working source.

        With require_source=False the stream starts even when no camera can
        be opened (active_source stays None); a camera can be chosen later
        with switch_source(). With True (the default) it raises RuntimeError.
        """
        super().__init__(daemon=True, name="BasiraVideoStream")

        self._sources: List[SourceType] = _normalize_sources(source, sources)
        self._width = int(width)
        self._height = int(height)
        self._target_fps = int(target_fps)
        self._labels: Dict[SourceType, str] = dict(labels) if labels else {}

        self._cap_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._state_lock)
        self._stop_event = threading.Event()

        self._cap: Optional[cv2.VideoCapture] = None
        self._active_source: Optional[SourceType] = None
        self._ok: bool = False
        self._frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._timestamps: deque[float] = deque(maxlen=max(2, fps_window))

        if not self._open_first_available(self._sources):
            if require_source:
                raise RuntimeError(
                    f"Unable to open any configured video source: {self._sources}"
                )
            logger.warning(
                "No video source could be opened (%s); starting without a camera",
                self._sources,
            )

    @property
    def active_source(self) -> Optional[SourceType]:
        """Currently active camera index or stream URL."""
        with self._state_lock:
            return self._active_source

    @property
    def source_label(self) -> str:
        """Human-readable name for the active camera source."""
        src = self.active_source
        if src is None:
            return "No Camera"
        return self._labels.get(src, default_source_label(src))

    @property
    def sources(self) -> List[SourceType]:
        """Configured candidate camera sources in toggle order."""
        return list(self._sources)

    @property
    def fps(self) -> float:
        """Rolling frames-per-second measured from captured frames."""
        with self._state_lock:
            if len(self._timestamps) < 2:
                return 0.0
            elapsed = self._timestamps[-1] - self._timestamps[0]
            if elapsed <= 0.0:
                return 0.0
            return (len(self._timestamps) - 1) / elapsed

    def start(self) -> "VideoStream":
        """Start the background frame-grabbing thread and return self."""
        if not self.is_alive():
            self._stop_event.clear()
            super().start()
        return self

    def run(self) -> None:
        """Continuously grab the newest frame until stop() is called."""
        while not self._stop_event.is_set():
            cap_read_ok = False
            frame: Optional[np.ndarray] = None

            with self._cap_lock:
                if self._cap is not None and self._cap.isOpened():
                    cap_read_ok, frame = self._cap.read()

            if cap_read_ok and frame is not None:
                now = time.perf_counter()
                with self._frame_cond:
                    self._ok = True
                    self._frame = frame
                    self._frame_seq += 1
                    self._timestamps.append(now)
                    self._frame_cond.notify_all()
            else:
                with self._state_lock:
                    self._ok = False
                # Avoid busy-spinning if a camera disconnects or is switching.
                time.sleep(0.01)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return (ok, frame_copy) for the most recent captured frame."""
        with self._state_lock:
            if not self._ok or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def read_latest(
        self, after_seq: int, timeout: float = 0.1
    ) -> Tuple[int, Optional[np.ndarray]]:
        """Wait up to timeout for a frame newer than after_seq.

        Returns (seq, frame_copy), or (after_seq, None) when no new frame
        arrived in time.
        """
        with self._frame_cond:
            got = self._frame_cond.wait_for(
                lambda: self._ok
                and self._frame is not None
                and self._frame_seq != after_seq,
                timeout=timeout,
            )
            if not got or self._frame is None:
                return after_seq, None
            return self._frame_seq, self._frame.copy()

    def switch_source(self, new_source: SourceType) -> bool:
        """Switch to new_source, resetting FPS stats and falling back on failure.

        Blocking: opening a device or network stream can take seconds. Call
        it from a worker thread, never from the web server's event loop.
        """
        with self._cap_lock:
            previous_source = self._active_source
            # Release first: many webcams cannot be opened twice at once.
            self._release_capture_locked()

            new_cap = self._open_capture(new_source)
            if new_cap is not None:
                self._cap = new_cap
                if new_source not in self._sources:
                    self._sources.append(new_source)
                self._reset_state(active_source=new_source)
                logger.info("Switched video source to %s", new_source)
                return True

            logger.warning(
                "Failed to open video source %s; attempting fallback", new_source
            )
            fallback_candidates = [
                s for s in ([previous_source] + self._sources)
                if s is not None and s != new_source
            ]
            for candidate in fallback_candidates:
                fallback_cap = self._open_capture(candidate)
                if fallback_cap is not None:
                    self._cap = fallback_cap
                    self._reset_state(active_source=candidate)
                    logger.info("Fell back to video source %s", candidate)
                    return False

            self._reset_state(active_source=None)
            logger.error("No fallback video source available")
            return False

    def toggle_source(self) -> bool:
        """Cycle to the next configured camera source in self.sources."""
        if len(self._sources) < 2:
            return False

        current = self.active_source
        if current in self._sources:
            next_index = (self._sources.index(current) + 1) % len(self._sources)
        else:
            next_index = 0
        return self.switch_source(self._sources[next_index])

    def stop(self) -> None:
        """Stop the capture thread and release camera resources cleanly."""
        self._stop_event.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=2.0)

        with self._cap_lock:
            self._release_capture_locked()

        self._reset_state(active_source=self._active_source)

    def _open_first_available(self, candidates: Sequence[SourceType]) -> bool:
        """Open the first working source from candidates."""
        with self._cap_lock:
            for candidate in candidates:
                cap = self._open_capture(candidate)
                if cap is not None:
                    self._cap = cap
                    self._reset_state(active_source=candidate)
                    return True
        return False

    @staticmethod
    def _new_capture(source: SourceType, backend: Optional[int]) -> cv2.VideoCapture:
        if isinstance(source, str):
            # Network streams and files: bound how long open/read may block.
            try:
                params = [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, NETWORK_TIMEOUT_MS,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, NETWORK_TIMEOUT_MS,
                ]
                return cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
            except (AttributeError, TypeError, cv2.error):
                return cv2.VideoCapture(source)
        if backend is not None:
            return cv2.VideoCapture(source, backend)
        return cv2.VideoCapture(source)

    def _open_capture(self, source: SourceType) -> Optional[cv2.VideoCapture]:
        """Open and configure a cv2.VideoCapture for the given source."""
        backends: List[Optional[int]] = [None]
        if isinstance(source, int) and sys.platform.startswith("win"):
            # DirectShow opens USB/virtual phone cameras faster on Windows;
            # fall back to default backend if DirectShow fails.
            backends = [cv2.CAP_DSHOW, None]

        for backend in backends:
            cap = self._new_capture(source, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            cap.set(cv2.CAP_PROP_FPS, self._target_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

        return None

    def _release_capture_locked(self) -> None:
        """Release self._cap while self._cap_lock is held."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _reset_state(self, active_source: Optional[SourceType]) -> None:
        """Clear cached frame and rolling FPS timestamps."""
        with self._state_lock:
            self._active_source = active_source
            self._ok = False
            self._frame = None
            self._timestamps.clear()


def _draw_overlay(
    frame: np.ndarray,
    label: str,
    source_id: Optional[SourceType],
    fps: float,
    status_note: str = "",
) -> np.ndarray:
    """Draw camera metadata and rolling FPS onto the preview frame."""
    lines = [
        f"Camera: {label}",
        f"Source ID: {source_id}",
        f"FPS: {fps:5.1f}",
        "Keys: [S] Switch Camera  |  [Q] Quit",
    ]
    if status_note:
        lines.append(status_note)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    thickness = 2
    padding = 10
    line_height = 28
    box_width = 460
    box_height = padding * 2 + line_height * len(lines)

    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (12 + box_width, 12 + box_height), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    for idx, text in enumerate(lines):
        y = 12 + padding + 20 + idx * line_height
        color = (0, 255, 180) if idx < 3 else (220, 220, 220)
        if status_note and idx == len(lines) - 1:
            color = (0, 165, 255)
        cv2.putText(frame, text, (24, y), font, scale, color, thickness, cv2.LINE_AA)

    return frame


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    window_name = "Basira-Net | 720p Camera Feed"
    stream = VideoStream(sources=[0, 1], width=1280, height=720, target_fps=60).start()
    status_message = ""
    status_until = 0.0

    try:
        while True:
            ok, frame = stream.read()
            if ok and frame is not None:
                note = status_message if time.perf_counter() < status_until else ""
                _draw_overlay(
                    frame,
                    label=stream.source_label,
                    source_id=stream.active_source,
                    fps=stream.fps,
                    status_note=note,
                )
                cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                switched = stream.toggle_source()
                status_message = (
                    f"Switched to {stream.source_label}"
                    if switched
                    else f"Switch failed; using {stream.source_label}"
                )
                status_until = time.perf_counter() + 2.5

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 0:
                break
    finally:
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
