"""Unit tests for rotation-, scale-, and handedness-invariant SOS gesture detection."""

from __future__ import annotations

import math

from defendher.vision.gesture import LandmarkPoint, is_sos_gesture


def _make_hand_landmarks(
    thumb_tucked: bool = True,
    fingers_curled: tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> list[LandmarkPoint]:
    """Build a synthetic 21-point normalized hand pose in local hand coordinates."""
    pts = [LandmarkPoint(0.0, 0.0) for _ in range(21)]
    pts[0] = LandmarkPoint(0.50, 0.80)  # WRIST

    # Thumb landmarks (1..4)
    pts[1] = LandmarkPoint(0.42, 0.72)
    pts[2] = LandmarkPoint(0.38, 0.62)
    if thumb_tucked:
        pts[3] = LandmarkPoint(0.45, 0.57)
        pts[4] = LandmarkPoint(0.54, 0.56)  # Tucked across palm toward ring/pinky base
    else:
        pts[3] = LandmarkPoint(0.31, 0.54)
        pts[4] = LandmarkPoint(0.24, 0.46)  # Extended thumb

    # Four fingers: (MCP, PIP, DIP, TIP)
    finger_specs = [
        (5, 6, 7, 8, 0.43),
        (9, 10, 11, 12, 0.50),
        (13, 14, 15, 16, 0.57),
        (17, 18, 19, 20, 0.64),
    ]
    for (mcp_i, pip_i, dip_i, tip_i, x), curled in zip(finger_specs, fingers_curled):
        pts[mcp_i] = LandmarkPoint(x, 0.52)
        if curled:
            pts[pip_i] = LandmarkPoint(x, 0.42)
            pts[dip_i] = LandmarkPoint(x, 0.50)
            pts[tip_i] = LandmarkPoint(x, 0.58)
        else:
            pts[pip_i] = LandmarkPoint(x, 0.40)
            pts[dip_i] = LandmarkPoint(x, 0.30)
            pts[tip_i] = LandmarkPoint(x, 0.20)

    return pts


def _transform_landmarks(
    pts: list[LandmarkPoint],
    angle_deg: float = 0.0,
    mirror_x: bool = False,
    scale: float = 1.0,
) -> list[LandmarkPoint]:
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cx, cy = 0.5, 0.5
    out: list[LandmarkPoint] = []
    for p in pts:
        dx = (1.0 - p.x if mirror_x else p.x) - cx
        dy = p.y - cy
        rx = (dx * cos_a - dy * sin_a) * scale + cx
        ry = (dx * sin_a + dy * cos_a) * scale + cy
        out.append(LandmarkPoint(rx, ry, p.z))
    return out


def test_sos_gesture_detected_in_canonical_pose():
    pts = _make_hand_landmarks(thumb_tucked=True, fingers_curled=(True, True, True, True))
    assert is_sos_gesture(pts) is True


def test_sos_gesture_is_rotation_scale_and_handedness_invariant():
    base = _make_hand_landmarks(thumb_tucked=True, fingers_curled=(True, True, True, True))
    for angle in (45, 90, 135, 180, 270):
        rotated = _transform_landmarks(base, angle_deg=angle, scale=0.65)
        assert is_sos_gesture(rotated) is True, f"Failed at rotation {angle}"

    mirrored = _transform_landmarks(base, angle_deg=30, mirror_x=True, scale=1.2)
    assert is_sos_gesture(mirrored) is True


def test_open_palm_is_not_sos():
    pts = _make_hand_landmarks(thumb_tucked=False, fingers_curled=(False, False, False, False))
    assert is_sos_gesture(pts) is False


def test_regular_fist_without_tucked_thumb_is_not_sos():
    pts = _make_hand_landmarks(thumb_tucked=False, fingers_curled=(True, True, True, True))
    assert is_sos_gesture(pts) is False


def test_peace_sign_with_tucked_thumb_is_not_sos():
    pts = _make_hand_landmarks(thumb_tucked=True, fingers_curled=(False, False, True, True))
    assert is_sos_gesture(pts) is False


def test_short_landmark_list_returns_false():
    assert is_sos_gesture([]) is False
    assert is_sos_gesture([LandmarkPoint(0.0, 0.0)] * 10) is False
