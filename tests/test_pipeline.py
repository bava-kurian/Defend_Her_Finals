"""Unit tests for face-to-person matching, EMA gender smoothing, and safety monitor."""

from __future__ import annotations

import numpy as np

from defendher.config import Config
from defendher.db import list_alerts
from defendher.vision.detector import DetectionResult, PersonBox, ThreatBox
from defendher.vision.gender import FaceBox, FaceGenderClassifier, match_faces_to_persons
from defendher.vision.gesture import HandDetection
from defendher.vision.pipeline import VisionService
from defendher.vision.tracker import SafetyEventMonitor


def test_match_faces_to_persons_picks_upper_body_face():
    persons = [
        PersonBox(track_id=1, x1=10, y1=10, x2=150, y2=310, confidence=0.9),
        PersonBox(track_id=2, x1=200, y1=20, x2=350, y2=320, confidence=0.85),
    ]
    faces = [
        FaceBox(x1=50, y1=25, x2=100, y2=80, confidence=0.95),     # Inside person 1 upper body
        FaceBox(x1=50, y1=240, x2=90, y2=280, confidence=0.99),    # Lower body false positive
        FaceBox(x1=240, y1=35, x2=290, y2=90, confidence=0.92),    # Inside person 2 upper body
    ]
    matches = match_faces_to_persons(faces, persons)
    assert matches[1].y1 == 25
    assert matches[2].y1 == 35


def test_gender_classifier_ema_retains_label_when_face_temporarily_hidden():
    clf = FaceGenderClassifier(min_gender_confidence=0.60, ema_alpha=0.5, refresh_interval=5)
    person = PersonBox(track_id=7, x1=10, y1=10, x2=200, y2=350, confidence=0.9)
    face = FaceBox(x1=60, y1=25, x2=130, y2=100, confidence=0.95)

    clf.detect_faces = lambda _frame: [face]  # type: ignore[method-assign]
    clf._classify_face_batch = lambda crops: [0.95] * len(crops)  # type: ignore[method-assign]

    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    preds1 = clf.classify_persons(frame, [person])
    assert preds1[7].label == "Female"
    assert preds1[7].confidence >= 0.9

    # Person turns away -> face disappears, track memory should preserve Female
    clf.detect_faces = lambda _frame: []  # type: ignore[method-assign]
    preds2 = clf.classify_persons(frame, [person])
    assert preds2[7].label == "Female"


def test_safety_monitor_temporal_confirmation_and_cooldown():
    mon = SafetyEventMonitor(
        sos_confirm_frames=3,
        sos_window_size=5,
        lone_woman_min_males=2,
        lone_woman_confirm_seconds=4.0,
        threat_confirm_frames=2,
        alert_cooldown_seconds=10.0,
    )

    # First two gesture frames shouldn't trigger yet
    r1 = mon.evaluate(True, 0, 1, [], now=0.0)
    r2 = mon.evaluate(True, 0, 1, [], now=0.5)
    assert r1["triggered_alerts"] == []
    assert r2["triggered_alerts"] == []

    # 3rd frame confirms SOS Gesture
    r3 = mon.evaluate(True, 0, 1, [], now=1.0)
    assert len(r3["triggered_alerts"]) == 1
    assert r3["triggered_alerts"][0]["category"] == "SOS Gesture"

    # Immediate next frame suppressed by cooldown
    r4 = mon.evaluate(True, 0, 1, [], now=2.0)
    assert r4["triggered_alerts"] == []

    # Lone woman condition sustained for >= 4s triggers Lone Woman Risk
    mon.evaluate(False, 2, 1, [], now=12.0)
    r5 = mon.evaluate(False, 2, 1, [], now=16.5)
    assert any(a["category"] == "Lone Woman Risk" for a in r5["triggered_alerts"])

    # Threat object confirmed on 2nd consecutive frame
    mon.evaluate(False, 1, 1, ["knife"], now=17.0)
    r6 = mon.evaluate(False, 1, 1, ["knife"], now=17.5)
    assert any(a["category"] == "Armed Threat" for a in r6["triggered_alerts"])


def test_vision_service_process_frame_persists_confirmed_alert(tmp_path):
    cfg = Config(
        DB_PATH=tmp_path / "vision.db",
        DATA_DIR=tmp_path,
        MODELS_DIR=tmp_path / "models",
        DISABLE_VISION_WORKER=True,
        SOS_CONFIRM_FRAMES=2,
    )
    from defendher.db import init_db

    init_db(cfg.DB_PATH)

    class StubDetector:
        def detect(self, _frame):
            return DetectionResult(
                persons=[PersonBox(track_id=1, x1=20, y1=20, x2=160, y2=300, confidence=0.92)],
                threats=[ThreatBox(label="knife", x1=90, y1=140, x2=120, y2=180, confidence=0.81)],
            )

    class StubGender:
        def classify_persons(self, _frame, _persons):
            from defendher.vision.gender import GenderPrediction

            return {1: GenderPrediction(label="Female", confidence=0.97)}

    class StubGesture:
        def detect(self, _rgb):
            return [HandDetection(landmarks=[], sos_detected=True, handedness="Right", confidence=0.9)]

    svc = VisionService(
        cfg,
        detector=StubDetector(),
        gender_classifier=StubGender(),
        gesture_detector=StubGesture(),
    )
    frame = np.zeros((320, 320, 3), dtype=np.uint8)

    _, state1 = svc.process_frame(frame, persist_alerts=True)
    assert state1.female_count == 1
    assert state1.male_count == 0
    assert state1.sos_triggered is False

    annotated, state2 = svc.process_frame(frame, persist_alerts=True)
    assert annotated.shape == frame.shape
    assert state2.sos_triggered is True
    assert state2.armed_threat is True
    alerts = list_alerts(cfg.DB_PATH)
    categories = {a["category"] for a in alerts}
    assert "SOS Gesture" in categories
    assert "Armed Threat" in categories
