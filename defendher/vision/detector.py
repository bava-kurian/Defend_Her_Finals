"""YOLO11 person tracking and weapon/threat detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PERSON_CLASS_ID = 0
THREAT_CLASS_MAP: dict[int, str] = {
    34: "baseball bat",
    43: "knife",
    76: "scissors",
}
TRACKED_CLASSES = [PERSON_CLASS_ID, *THREAT_CLASS_MAP.keys()]


@dataclass
class PersonBox:
    """Detected and tracked person bounding box."""

    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


@dataclass
class ThreatBox:
    """Detected potential weapon/threat bounding box."""

    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


@dataclass
class DetectionResult:
    """Structured detections for a single video frame."""

    persons: list[PersonBox] = field(default_factory=list)
    threats: list[ThreatBox] = field(default_factory=list)


class SceneDetector:
    """YOLO11 + ByteTrack detector for persons and threat objects."""

    def __init__(
        self,
        model_name: str = "yolo11s.pt",
        models_dir: Path | str = "models",
        person_conf: float = 0.45,
        threat_conf: float = 0.50,
    ) -> None:
        self.model_name = model_name
        self.models_dir = Path(models_dir)
        self.person_conf = person_conf
        self.threat_conf = threat_conf
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO

        self.models_dir.mkdir(parents=True, exist_ok=True)
        local_weights = self.models_dir / Path(self.model_name).name
        target = str(local_weights) if local_weights.exists() else self.model_name
        # If downloading by model name, keep weights inside models_dir when possible
        if not Path(target).exists() and not Path(self.model_name).is_absolute():
            target = str(local_weights)
        self._model = YOLO(target)

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Run person tracking and threat detection on a BGR frame."""
        self._ensure_loaded()
        min_conf = min(self.person_conf, self.threat_conf)
        results = self._model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=TRACKED_CLASSES,
            conf=min_conf,
            verbose=False,
        )
        output = DetectionResult()
        if not results:
            return output

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return output

        h, w = frame.shape[:2]
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else list(range(-1, -len(xyxy) - 1, -1))
        )

        for idx, (box, conf, cls_id) in enumerate(zip(xyxy, confs, classes)):
            x1 = max(0, min(w - 1, int(box[0])))
            y1 = max(0, min(h - 1, int(box[1])))
            x2 = max(0, min(w, int(box[2])))
            y2 = max(0, min(h, int(box[3])))
            if x2 <= x1 or y2 <= y1:
                continue

            if cls_id == PERSON_CLASS_ID and conf >= self.person_conf:
                track_id = int(ids[idx])
                output.persons.append(
                    PersonBox(
                        track_id=track_id,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=float(conf),
                    )
                )
            elif cls_id in THREAT_CLASS_MAP and conf >= self.threat_conf:
                output.threats.append(
                    ThreatBox(
                        label=THREAT_CLASS_MAP[cls_id],
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=float(conf),
                    )
                )

        return output
