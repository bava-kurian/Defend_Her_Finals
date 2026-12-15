"""Rotation-, scale-, and handedness-invariant SOS Signal-for-Help gesture detector."""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_FILE = "hand_landmarker.task"

# MediaPipe 21-point hand landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass
class LandmarkPoint:
    """Minimal 3D normalized landmark representation."""

    x: float
    y: float
    z: float = 0.0


@dataclass
class HandDetection:
    """Analyzed hand landmarks and SOS gesture result."""

    landmarks: list[LandmarkPoint]
    sos_detected: bool
    handedness: str = "Unknown"
    confidence: float = 0.0


def _dist(a: LandmarkPoint, b: LandmarkPoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _cosine_angle(a: LandmarkPoint, b: LandmarkPoint, c: LandmarkPoint) -> float:
    """Return cosine of angle ABC; 1.0 means straight, <= 0.0 means >= 90deg bend."""
    v1x, v1y = a.x - b.x, a.y - b.y
    v2x, v2y = c.x - b.x, c.y - b.y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 1.0
    # Vector BA vs BC: straight finger has BA and BC pointing in opposite directions (-1.0),
    # bent finger has BA and BC pointing closer together (> -0.2).
    return (v1x * v2x + v1y * v2y) / (n1 * n2)


def is_sos_gesture(landmarks: Sequence[LandmarkPoint]) -> bool:
    """Detect the Signal-for-Help gesture (thumb tucked across palm, 4 fingers closed over it).

    Uses normalized distances and joint angles relative to palm scale and palm center,
    making detection invariant to hand rotation, camera distance, and left/right handedness.
    """
    if len(landmarks) < 21:
        return False

    wrist = landmarks[WRIST]
    middle_mcp = landmarks[MIDDLE_MCP]
    palm_scale = _dist(wrist, middle_mcp)
    if palm_scale < 1e-4:
        return False

    palm_points = (
        wrist,
        landmarks[INDEX_MCP],
        middle_mcp,
        landmarks[RING_MCP],
        landmarks[PINKY_MCP],
    )
    palm_center = LandmarkPoint(
        x=sum(p.x for p in palm_points) / len(palm_points),
        y=sum(p.y for p in palm_points) / len(palm_points),
    )

    # 1. Verify all four fingers (index, middle, ring, pinky) are curled/closed
    finger_triplets = (
        (INDEX_MCP, INDEX_PIP, INDEX_TIP),
        (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
        (RING_MCP, RING_PIP, RING_TIP),
        (PINKY_MCP, PINKY_PIP, PINKY_TIP),
    )
    for mcp_i, pip_i, tip_i in finger_triplets:
        mcp = landmarks[mcp_i]
        pip = landmarks[pip_i]
        tip = landmarks[tip_i]

        tip_to_wrist = _dist(tip, wrist)
        pip_to_wrist = _dist(pip, wrist)
        tip_to_palm = _dist(tip, palm_center)
        pip_cos = _cosine_angle(mcp, pip, tip)

        # Curled finger: fingertip pulled closer to wrist/palm than extended posture,
        # and PIP joint is significantly flexed (cosine > -0.25 means angle < ~104 deg).
        is_curled = (
            (tip_to_wrist < pip_to_wrist * 1.08 or tip_to_palm < 0.72 * palm_scale)
            and pip_cos > -0.25
        )
        if not is_curled:
            return False

    # 2. Verify thumb is tucked across the palm (towards ring/pinky base, inside palm radius)
    thumb_tip = landmarks[THUMB_TIP]
    thumb_mcp = landmarks[THUMB_MCP]
    pinky_mcp = landmarks[PINKY_MCP]
    ring_mcp = landmarks[RING_MCP]

    thumb_near_palm = _dist(thumb_tip, palm_center) < 0.85 * palm_scale
    thumb_crossed_inward = (
        _dist(thumb_tip, pinky_mcp) < _dist(thumb_mcp, pinky_mcp) * 0.96
        or _dist(thumb_tip, ring_mcp) < _dist(thumb_mcp, ring_mcp) * 0.94
    )
    # Reject thumbs-up / extended thumb postures where thumb tip is far from index MCP & palm
    thumb_not_extended = _dist(thumb_tip, landmarks[INDEX_MCP]) < 1.05 * palm_scale

    return thumb_near_palm and thumb_crossed_inward and thumb_not_extended


class SOSGestureDetector:
    """MediaPipe Tasks HandLandmarker wrapper for multi-hand SOS gesture detection."""

    def __init__(self, models_dir: Path | str = "models", max_hands: int = 4) -> None:
        self.models_dir = Path(models_dir)
        self.max_hands = max_hands
        self._landmarker = None

    def _ensure_loaded(self) -> None:
        if self._landmarker is not None:
            return
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.models_dir / HAND_LANDMARKER_FILE
        if not model_path.exists():
            urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            num_hands=self.max_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        """Detect hands in an RGB image and evaluate SOS gesture per hand."""
        self._ensure_loaded()
        import mediapipe as mp

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect(mp_img)

        detections: list[HandDetection] = []
        if not result.hand_landmarks:
            return detections

        for idx, hand_lms in enumerate(result.hand_landmarks):
            pts = [LandmarkPoint(x=float(lm.x), y=float(lm.y), z=float(lm.z)) for lm in hand_lms]
            handedness = "Unknown"
            score = 0.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness = str(cat.category_name or "Unknown")
                score = float(cat.score or 0.0)

            detections.append(
                HandDetection(
                    landmarks=pts,
                    sos_detected=is_sos_gesture(pts),
                    handedness=handedness,
                    confidence=score,
                )
            )
        return detections
