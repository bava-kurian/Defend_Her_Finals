"""Baseline video surveillance pipeline (upgraded in modular components)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from defendher.config import Config
from defendher.db import insert_sos_alert


@dataclass
class FrameState:
    """Latest processed surveillance telemetry."""

    male_count: int = 0
    female_count: int = 0
    unknown_count: int = 0
    total_persons: int = 0
    sos_triggered: bool = False
    lone_woman_risk: bool = False
    armed_threat: bool = False
    threat_level: str = "normal"
    active_alerts: list[dict[str, Any]] = field(default_factory=list)
    fps: float = 0.0
    camera_active: bool = False
    demo_mode: bool = False
    updated_at: str = ""
    detections: list[dict[str, Any]] = field(default_factory=list)


class VisionService:
    """Thread-safe background video capture and inference service."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._jpeg_bytes: bytes = self._encode_placeholder("Initializing DefendHer AI...")
        self._state = FrameState()

    def start(self) -> None:
        if self._running or self.config.DISABLE_VISION_WORKER:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="DefendHerVision")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._jpeg_bytes

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            s = self._state
            return {
                "male_count": s.male_count,
                "female_count": s.female_count,
                "unknown_count": s.unknown_count,
                "total_persons": s.total_persons,
                "sos_triggered": s.sos_triggered,
                "lone_woman_risk": s.lone_woman_risk,
                "armed_threat": s.armed_threat,
                "threat_level": s.threat_level,
                "alerts": list(s.active_alerts),
                "fps": round(s.fps, 1),
                "camera_active": s.camera_active,
                "demo_mode": s.demo_mode,
                "updated_at": s.updated_at,
                "detections": list(s.detections),
            }

    def _run_loop(self) -> None:
        source: int | str = int(self.config.CAMERA_SOURCE) if self.config.CAMERA_SOURCE.isdigit() else self.config.CAMERA_SOURCE
        cap = cv2.VideoCapture(source)
        camera_ok = cap.isOpened()
        if camera_ok:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.FRAME_HEIGHT)

        interval = 1.0 / max(self.config.TARGET_FPS, 1.0)
        try:
            while self._running:
                t0 = time.perf_counter()
                if camera_ok:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        frame = self._build_demo_frame("Camera signal lost — standby")
                        demo_mode = True
                    else:
                        demo_mode = False
                else:
                    frame = self._build_demo_frame("No physical camera detected (Standby Mode)")
                    demo_mode = True

                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok:
                    elapsed = max(time.perf_counter() - t0, 1e-3)
                    with self._lock:
                        self._jpeg_bytes = buf.tobytes()
                        self._state.camera_active = camera_ok and not demo_mode
                        self._state.demo_mode = demo_mode
                        self._state.fps = 1.0 / elapsed
                        self._state.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                sleep_for = interval - (time.perf_counter() - t0)
                if sleep_for > 0:
                    time.sleep(sleep_for)
        finally:
            if cap is not None:
                cap.release()

    def record_alert(
        self,
        details: str,
        category: str,
        location: str | None = None,
        male_count: int = 0,
        female_count: int = 0,
    ) -> dict[str, Any]:
        loc = location or f"Lat: {self.config.DEFAULT_LAT}, Lng: {self.config.DEFAULT_LNG}"
        return insert_sos_alert(
            self.config.DB_PATH,
            details=details,
            location=loc,
            category=category,
            male_count=male_count,
            female_count=female_count,
            latitude=self.config.DEFAULT_LAT,
            longitude=self.config.DEFAULT_LNG,
        )

    def _build_demo_frame(self, status_text: str) -> np.ndarray:
        frame = np.zeros((self.config.FRAME_HEIGHT, self.config.FRAME_WIDTH, 3), dtype=np.uint8)
        frame[:] = (24, 20, 34)
        cv2.putText(
            frame,
            "DEFENDHER SURVEILLANCE",
            (36, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (214, 180, 252),
            2,
        )
        cv2.putText(
            frame,
            status_text,
            (36, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 185, 205),
            1,
        )
        cv2.putText(
            frame,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            (36, self.config.FRAME_HEIGHT - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (140, 150, 175),
            1,
        )
        return frame

    def _encode_placeholder(self, text: str) -> bytes:
        frame = self._build_demo_frame(text)
        _, buf = cv2.imencode(".jpg", frame)
        return buf.tobytes()
