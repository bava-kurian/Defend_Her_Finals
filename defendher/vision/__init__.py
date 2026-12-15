"""Computer vision pipeline package for DefendHer."""

from defendher.vision.detector import DetectionResult, PersonBox, SceneDetector, ThreatBox
from defendher.vision.gender import FaceBox, FaceGenderClassifier, GenderPrediction
from defendher.vision.gesture import HandDetection, LandmarkPoint, SOSGestureDetector, is_sos_gesture
from defendher.vision.pipeline import FrameState, VisionService
from defendher.vision.tracker import SafetyEventMonitor

__all__ = [
    "DetectionResult",
    "FaceBox",
    "FaceGenderClassifier",
    "FrameState",
    "GenderPrediction",
    "HandDetection",
    "LandmarkPoint",
    "PersonBox",
    "SOSGestureDetector",
    "SafetyEventMonitor",
    "SceneDetector",
    "ThreatBox",
    "VisionService",
    "is_sos_gesture",
]
