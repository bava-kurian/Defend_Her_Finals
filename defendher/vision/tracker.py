"""Temporal confirmation and alert cooldown tracking for surveillance events."""

from __future__ import annotations

import time
from collections import deque


class SafetyEventMonitor:
    """Applies temporal smoothing and cooldown deduplication across surveillance signals."""

    def __init__(
        self,
        sos_confirm_frames: int = 3,
        sos_window_size: int = 5,
        lone_woman_min_males: int = 2,
        lone_woman_confirm_seconds: float = 5.0,
        threat_confirm_frames: int = 2,
        alert_cooldown_seconds: float = 15.0,
    ) -> None:
        self.sos_confirm_frames = sos_confirm_frames
        self.sos_window: deque[bool] = deque(maxlen=max(sos_window_size, sos_confirm_frames))
        self.lone_woman_min_males = lone_woman_min_males
        self.lone_woman_confirm_seconds = lone_woman_confirm_seconds
        self.threat_confirm_frames = threat_confirm_frames
        self.threat_window: deque[bool] = deque(maxlen=max(4, threat_confirm_frames))
        self.alert_cooldown_seconds = alert_cooldown_seconds

        self._lone_woman_started_at: float | None = None
        self._last_alert_at: dict[str, float] = {}

    def _can_emit(self, category: str, now: float) -> bool:
        last = self._last_alert_at.get(category)
        if last is None or (now - last) >= self.alert_cooldown_seconds:
            self._last_alert_at[category] = now
            return True
        return False

    def evaluate(
        self,
        gesture_detected: bool,
        male_count: int,
        female_count: int,
        threat_labels: list[str],
        now: float | None = None,
    ) -> dict[str, object]:
        """Evaluate raw frame signals and return smoothed active states and newly triggered alerts."""
        ts = time.monotonic() if now is None else now
        triggered: list[dict[str, str]] = []

        # 1. SOS Gesture temporal confirmation (N hits inside sliding window)
        self.sos_window.append(gesture_detected)
        gesture_confirmed = sum(self.sos_window) >= self.sos_confirm_frames
        if gesture_confirmed and self._can_emit("SOS Gesture", ts):
            triggered.append(
                {
                    "category": "SOS Gesture",
                    "details": "SOS Gesture Detected (Signal for Help confirmed)",
                }
            )

        # 2. Lone Woman Risk sustained condition
        lone_condition = female_count == 1 and male_count >= self.lone_woman_min_males
        lone_confirmed = False
        if lone_condition:
            if self._lone_woman_started_at is None:
                self._lone_woman_started_at = ts
            elif (ts - self._lone_woman_started_at) >= self.lone_woman_confirm_seconds:
                lone_confirmed = True
                if self._can_emit("Lone Woman Risk", ts):
                    triggered.append(
                        {
                            "category": "Lone Woman Risk",
                            "details": (
                                f"Lone Women SOS: 1 female with {male_count} males "
                                f"for {self.lone_woman_confirm_seconds:.0f}s+"
                            ),
                        }
                    )
        else:
            self._lone_woman_started_at = None

        # 3. Armed / Threat object temporal confirmation
        self.threat_window.append(len(threat_labels) > 0)
        armed_confirmed = sum(self.threat_window) >= self.threat_confirm_frames
        if armed_confirmed and threat_labels and self._can_emit("Armed Threat", ts):
            unique_items = ", ".join(sorted(set(threat_labels)))
            triggered.append(
                {
                    "category": "Armed Threat",
                    "details": f"Armed SOS: {unique_items} detected in frame",
                }
            )

        threat_level = "normal"
        if gesture_confirmed or armed_confirmed:
            threat_level = "critical"
        elif lone_confirmed or lone_condition:
            threat_level = "elevated"

        return {
            "gesture_confirmed": gesture_confirmed,
            "lone_woman_risk": lone_confirmed,
            "armed_threat": armed_confirmed,
            "threat_level": threat_level,
            "triggered_alerts": triggered,
        }
