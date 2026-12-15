"""Unified multi-model video surveillance pipeline for DefendHer."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from defendher.config import Config
from defendher.db import insert_sos_alert
from defendher.vision.detector import DetectionResult, SceneDetector
from defendher.vision.gender import FaceGenderClassifier, GenderPrediction
from defendher.vision.gesture import HAND_CONNECTIONS, HandDetection, SOSGestureDetector
from defendher.vision.tracker import SafetyEventMonitor

logger = logging.getLogger(__name__)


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
    models_ready: bool = False
    updated_at: str = ""
    detections: list[dict[str, Any]] = field(default_factory=list)


def annotate_frame(
    frame: np.ndarray,
    det_result: DetectionResult,
    gender_map: dict[int, GenderPrediction],
    hands: list[HandDetection],
    threat_level: str,
    sos_active: bool,
) -> np.ndarray:
    """Draw person boxes, face boxes, hand landmarks, and threat status onto a frame copy."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    for idx, person in enumerate(det_result.persons):
        key = person.track_id if person.track_id >= 0 else -(idx + 1)
        pred = gender_map.get(key, GenderPrediction(label="Unknown", confidence=0.0))

        if pred.label == "Female":
            color = (214, 114, 244)  # Rose-violet BGR
        elif pred.label == "Male":
            color = (245, 165, 66)   # Sky-blue BGR
        else:
            color = (160, 174, 192)  # Slate BGR

        cv2.rectangle(canvas, (person.x1, person.y1), (person.x2, person.y2), color, 2)
        tag = f"#{person.track_id} {pred.label}" if person.track_id >= 0 else pred.label
        if pred.confidence > 0:
            tag += f" {pred.confidence:.0%}"

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty1 = max(0, person.y1 - th - 10)
        cv2.rectangle(canvas, (person.x1, ty1), (person.x1 + tw + 10, person.y1), color, -1)
        cv2.putText(
            canvas,
            tag,
            (person.x1 + 5, max(14, person.y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (15, 15, 22),
            1,
            cv2.LINE_AA,
        )

        if pred.face_box is not None:
            fb = pred.face_box
            cv2.rectangle(canvas, (fb.x1, fb.y1), (fb.x2, fb.y2), (255, 255, 255), 1)

    for threat in det_result.threats:
        cv2.rectangle(canvas, (threat.x1, threat.y1), (threat.x2, threat.y2), (48, 59, 255), 2)
        t_label = f"THREAT: {threat.label.upper()} ({threat.confidence:.0%})"
        cv2.putText(
            canvas,
            t_label,
            (threat.x1, max(18, threat.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (48, 59, 255),
            2,
            cv2.LINE_AA,
        )

    for hand in hands:
        l_color = (48, 59, 255) if hand.sos_detected else (94, 212, 118)
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(canvas, pts[a], pts[b], l_color, 2, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(canvas, (px, py), 3, (255, 255, 255), -1)

    if sos_active or threat_level == "critical":
        cv2.rectangle(canvas, (0, 0), (w, 38), (38, 38, 220), -1)
        cv2.putText(
            canvas,
            "SOS ALERT ACTIVE - EMERGENCY PROTOCOL TRIGGERED",
            (16, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    elif threat_level == "elevated":
        cv2.rectangle(canvas, (0, 0), (w, 34), (20, 130, 230), -1)
        cv2.putText(
            canvas,
            "ELEVATED RISK: LONE WOMAN SURROUNDED",
            (16, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas


class VisionService:
    """Thread-safe background video capture and multi-model AI inference service."""

    def __init__(
        self,
        config: Config,
        detector: SceneDetector | None = None,
        gender_classifier: FaceGenderClassifier | None = None,
        gesture_detector: SOSGestureDetector | None = None,
        monitor: SafetyEventMonitor | None = None,
    ) -> None:
        self.config = config
        self.detector = detector or SceneDetector(
            model_name=config.YOLO_MODEL,
            models_dir=config.MODELS_DIR,
            person_conf=config.PERSON_CONF_THRESHOLD,
            threat_conf=config.THREAT_CONF_THRESHOLD,
        )
        self.gender_classifier = gender_classifier or FaceGenderClassifier(
            models_dir=config.MODELS_DIR,
            gender_model_id=config.GENDER_MODEL_ID,
            face_conf_threshold=config.FACE_CONF_THRESHOLD,
            min_gender_confidence=config.GENDER_MIN_CONFIDENCE,
        )
        self.gesture_detector = gesture_detector or SOSGestureDetector(
            models_dir=config.MODELS_DIR,
            max_hands=4,
        )
        self.monitor = monitor or SafetyEventMonitor(
            sos_confirm_frames=config.SOS_CONFIRM_FRAMES,
            lone_woman_min_males=config.LONE_WOMAN_MIN_MALES,
            lone_woman_confirm_seconds=config.LONE_WOMAN_CONFIRM_SECONDS,
            alert_cooldown_seconds=config.ALERT_COOLDOWN_SECONDS,
        )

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
            self._thread.join(timeout=3.0)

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
                "models_ready": s.models_ready,
                "updated_at": s.updated_at,
                "detections": list(s.detections),
            }

    def process_frame(self, frame_bgr: np.ndarray, persist_alerts: bool = True) -> tuple[np.ndarray, FrameState]:
        """Run person tracking, face-based gender classification, and SOS gesture recognition."""
        det_result = self.detector.detect(frame_bgr)
        gender_map = self.gender_classifier.classify_persons(frame_bgr, det_result.persons)

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        hands = self.gesture_detector.detect(rgb_frame)

        male_count = 0
        female_count = 0
        unknown_count = 0
        detections_meta: list[dict[str, Any]] = []

        for idx, person in enumerate(det_result.persons):
            key = person.track_id if person.track_id >= 0 else -(idx + 1)
            pred = gender_map.get(key, GenderPrediction(label="Unknown", confidence=0.0))
            if pred.label == "Male":
                male_count += 1
            elif pred.label == "Female":
                female_count += 1
            else:
                unknown_count += 1

            detections_meta.append(
                {
                    "track_id": person.track_id,
                    "gender": pred.label,
                    "gender_confidence": round(pred.confidence, 3),
                    "person_confidence": round(person.confidence, 3),
                    "has_face": pred.face_box is not None,
                }
            )

        raw_gesture = any(h.sos_detected for h in hands)
        threat_labels = [t.label for t in det_result.threats]
        eval_res = self.monitor.evaluate(
            gesture_detected=raw_gesture,
            male_count=male_count,
            female_count=female_count,
            threat_labels=threat_labels,
        )

        persisted: list[dict[str, Any]] = []
        if persist_alerts:
            for item in eval_res["triggered_alerts"]:
                saved = self.record_alert(
                    details=item["details"],
                    category=item["category"],
                    male_count=male_count,
                    female_count=female_count,
                )
                persisted.append(saved)

        sos_active = bool(eval_res["gesture_confirmed"] or eval_res["armed_threat"])
        annotated = annotate_frame(
            frame_bgr,
            det_result=det_result,
            gender_map=gender_map,
            hands=hands,
            threat_level=str(eval_res["threat_level"]),
            sos_active=sos_active,
        )

        state = FrameState(
            male_count=male_count,
            female_count=female_count,
            unknown_count=unknown_count,
            total_persons=len(det_result.persons),
            sos_triggered=bool(persisted or sos_active),
            lone_woman_risk=bool(eval_res["lone_woman_risk"]),
            armed_threat=bool(eval_res["armed_threat"]),
            threat_level=str(eval_res["threat_level"]),
            active_alerts=persisted,
            models_ready=True,
            updated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            detections=detections_meta,
        )
        return annotated, state

    def _run_loop(self) -> None:
        source: int | str = (
            int(self.config.CAMERA_SOURCE)
            if self.config.CAMERA_SOURCE.isdigit()
            else self.config.CAMERA_SOURCE
        )
        cap = cv2.VideoCapture(source)
        camera_ok = cap.isOpened()
        if camera_ok:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.FRAME_HEIGHT)

        interval = 1.0 / max(self.config.TARGET_FPS, 1.0)
        try:
            while self._running:
                t0 = time.perf_counter()
                demo_mode = False
                if camera_ok:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        frame = self._build_demo_frame("Camera signal lost — standby mode")
                        demo_mode = True
                else:
                    frame = self._build_demo_frame("No physical camera attached — standby mode")
                    demo_mode = True

                if demo_mode:
                    annotated = frame
                    state = FrameState(
                        camera_active=False,
                        demo_mode=True,
                        models_ready=False,
                        updated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    )
                else:
                    try:
                        annotated, state = self.process_frame(frame, persist_alerts=True)
                        state.camera_active = True
                        state.demo_mode = False
                    except Exception as exc:
                        logger.exception("Vision inference error: %s", exc)
                        annotated = frame
                        state = FrameState(
                            camera_active=True,
                            demo_mode=False,
                            models_ready=False,
                            updated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        )

                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok:
                    elapsed = max(time.perf_counter() - t0, 1e-3)
                    state.fps = 1.0 / elapsed
                    with self._lock:
                        self._jpeg_bytes = buf.tobytes()
                        self._state = state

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
        frame[:] = (22, 19, 34)
        cv2.putText(
            frame,
            "DEFENDHER AI SURVEILLANCE",
            (36, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (214, 180, 252),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            status_text,
            (36, 106),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 185, 205),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Models: {self.config.YOLO_MODEL} | YuNet | ViT-Gender | HandLandmarker",
            (36, 144),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (140, 152, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            (36, self.config.FRAME_HEIGHT - 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (140, 150, 175),
            1,
            cv2.LINE_AA,
        )
        return frame

    def _encode_placeholder(self, text: str) -> bytes:
        frame = self._build_demo_frame(text)
        _, buf = cv2.imencode(".jpg", frame)
        return buf.tobytes()
