"""YuNet face detection + ViT gender classification with per-track EMA smoothing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from defendher.vision.detector import PersonBox

YUNET_REPO = "opencv/face_detection_yunet"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"


@dataclass
class FaceBox:
    """Detected face bounding box and detection confidence."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


@dataclass
class GenderPrediction:
    """Gender classification output for a tracked person."""

    label: str
    confidence: float
    face_box: FaceBox | None = None


@dataclass
class _TrackMemory:
    p_female_ema: float
    samples: int
    last_frame_idx: int
    last_seen_ts: float


def match_faces_to_persons(
    faces: Iterable[FaceBox],
    persons: Iterable[PersonBox],
) -> dict[int, FaceBox]:
    """Associate each person track with the best face located in its upper body region."""
    person_list = list(persons)
    face_list = list(faces)
    matches: dict[int, FaceBox] = {}

    for idx, person in enumerate(person_list):
        key = person.track_id if person.track_id >= 0 else -(idx + 1)
        upper_y_limit = person.y1 + (person.y2 - person.y1) * 0.62
        best_face: FaceBox | None = None
        best_score = -1.0

        for face in face_list:
            cx, cy = face.center
            if person.x1 <= cx <= person.x2 and person.y1 <= cy <= upper_y_limit:
                score = face.confidence * max(face.area, 1)
                if score > best_score:
                    best_score = score
                    best_face = face

        if best_face is not None:
            matches[key] = best_face

    return matches


def extract_padded_face_crop(
    frame_rgb: np.ndarray,
    face: FaceBox,
    pad_ratio: float = 0.25,
) -> np.ndarray | None:
    """Extract a padded RGB crop around a detected face for ViT classification."""
    h, w = frame_rgb.shape[:2]
    fw = face.x2 - face.x1
    fh = face.y2 - face.y1
    if fw < 12 or fh < 12:
        return None
    pad_x = int(fw * pad_ratio)
    pad_y = int(fh * pad_ratio)
    x1 = max(0, face.x1 - pad_x)
    y1 = max(0, face.y1 - pad_y)
    x2 = min(w, face.x2 + pad_x)
    y2 = min(h, face.y2 + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame_rgb[y1:y2, x1:x2]


class FaceGenderClassifier:
    """Two-stage YuNet face detector + ViT gender classifier with track-level smoothing."""

    def __init__(
        self,
        models_dir: Path | str = "models",
        gender_model_id: str = "rizvandwiki/gender-classification-2",
        face_conf_threshold: float = 0.60,
        min_gender_confidence: float = 0.60,
        ema_alpha: float = 0.45,
        refresh_interval: int = 8,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.gender_model_id = gender_model_id
        self.face_conf_threshold = face_conf_threshold
        self.min_gender_confidence = min_gender_confidence
        self.ema_alpha = ema_alpha
        self.refresh_interval = refresh_interval

        self._face_detector = None
        self._processor = None
        self._classifier = None
        self._female_idx = 0
        self._male_idx = 1
        self._memory: dict[int, _TrackMemory] = {}
        self._frame_idx = 0

    def _ensure_loaded(self) -> None:
        if self._face_detector is not None and self._classifier is not None:
            return
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.models_dir.mkdir(parents=True, exist_ok=True)
        yunet_local = self.models_dir / YUNET_FILE
        if not yunet_local.exists():
            downloaded = hf_hub_download(YUNET_REPO, YUNET_FILE)
            yunet_local.write_bytes(Path(downloaded).read_bytes())

        self._face_detector = cv2.FaceDetectorYN.create(
            str(yunet_local),
            "",
            (640, 480),
            self.face_conf_threshold,
            0.3,
            100,
        )

        self._processor = AutoImageProcessor.from_pretrained(self.gender_model_id)
        self._classifier = AutoModelForImageClassification.from_pretrained(self.gender_model_id)
        self._classifier.eval()

        id2label = {int(k): str(v).lower() for k, v in self._classifier.config.id2label.items()}
        for idx, name in id2label.items():
            if "female" in name:
                self._female_idx = idx
            elif "male" in name:
                self._male_idx = idx

    def detect_faces(self, frame_bgr: np.ndarray) -> list[FaceBox]:
        """Detect faces in a BGR frame using OpenCV YuNet."""
        self._ensure_loaded()
        h, w = frame_bgr.shape[:2]
        self._face_detector.setInputSize((w, h))
        _, raw_faces = self._face_detector.detect(frame_bgr)
        if raw_faces is None:
            return []

        faces: list[FaceBox] = []
        for det in raw_faces:
            x, y, fw, fh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
            conf = float(det[-1])
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + fw)
            y2 = min(h, y + fh)
            if x2 > x1 and y2 > y1:
                faces.append(FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf))
        return faces

    def _classify_face_batch(self, crops_rgb: list[np.ndarray]) -> list[float]:
        """Return P(Female) for each RGB face crop in a single batched forward pass."""
        if not crops_rgb:
            return []
        import torch
        from PIL import Image

        pil_images = [Image.fromarray(crop) for crop in crops_rgb]
        inputs = self._processor(images=pil_images, return_tensors="pt")
        with torch.no_grad():
            logits = self._classifier(**inputs).logits
            probs = logits.softmax(dim=-1)
        return [float(row[self._female_idx].item()) for row in probs]

    def classify_persons(
        self,
        frame_bgr: np.ndarray,
        persons: list[PersonBox],
    ) -> dict[int, GenderPrediction]:
        """Classify gender for tracked persons using YuNet faces and EMA smoothing."""
        self._frame_idx += 1
        now = time.monotonic()
        self._prune_stale_tracks(now)

        if not persons:
            return {}

        faces = self.detect_faces(frame_bgr)
        matched_faces = match_faces_to_persons(faces, persons)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        to_infer_keys: list[int] = []
        to_infer_crops: list[np.ndarray] = []

        for idx, person in enumerate(persons):
            key = person.track_id if person.track_id >= 0 else -(idx + 1)
            face = matched_faces.get(key)
            if face is None:
                continue

            mem = self._memory.get(key)
            needs_refresh = (
                mem is None
                or key < 0
                or (self._frame_idx - mem.last_frame_idx) >= self.refresh_interval
                or abs(mem.p_female_ema - 0.5) < 0.25
            )
            if needs_refresh:
                crop = extract_padded_face_crop(frame_rgb, face)
                if crop is not None:
                    to_infer_keys.append(key)
                    to_infer_crops.append(crop)

        if to_infer_crops:
            probs_female = self._classify_face_batch(to_infer_crops)
            for key, p_fem in zip(to_infer_keys, probs_female):
                mem = self._memory.get(key)
                if mem is None or key < 0:
                    self._memory[key] = _TrackMemory(
                        p_female_ema=p_fem,
                        samples=1,
                        last_frame_idx=self._frame_idx,
                        last_seen_ts=now,
                    )
                else:
                    mem.p_female_ema = self.ema_alpha * p_fem + (1.0 - self.ema_alpha) * mem.p_female_ema
                    mem.samples += 1
                    mem.last_frame_idx = self._frame_idx
                    mem.last_seen_ts = now

        predictions: dict[int, GenderPrediction] = {}
        for idx, person in enumerate(persons):
            key = person.track_id if person.track_id >= 0 else -(idx + 1)
            face = matched_faces.get(key)
            mem = self._memory.get(key)
            if mem is None:
                predictions[key] = GenderPrediction(label="Unknown", confidence=0.0, face_box=face)
                continue

            mem.last_seen_ts = now
            p_fem = mem.p_female_ema
            if p_fem >= self.min_gender_confidence:
                predictions[key] = GenderPrediction(label="Female", confidence=p_fem, face_box=face)
            elif (1.0 - p_fem) >= self.min_gender_confidence:
                predictions[key] = GenderPrediction(label="Male", confidence=1.0 - p_fem, face_box=face)
            else:
                predictions[key] = GenderPrediction(
                    label="Unknown",
                    confidence=max(p_fem, 1.0 - p_fem),
                    face_box=face,
                )

        return predictions

    def _prune_stale_tracks(self, now: float, ttl_seconds: float = 30.0) -> None:
        stale = [k for k, v in self._memory.items() if k < 0 or (now - v.last_seen_ts) > ttl_seconds]
        for k in stale:
            self._memory.pop(k, None)
