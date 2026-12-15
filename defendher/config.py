"""Configuration settings for DefendHer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    """Application configuration loaded from environment variables with safe defaults."""

    SECRET_KEY: str = os.getenv("DEFENDHER_SECRET_KEY", "defendher-dev-secret-change-me")
    HOST: str = os.getenv("DEFENDHER_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("DEFENDHER_PORT", "5000"))
    DEBUG: bool = os.getenv("DEFENDHER_DEBUG", "false").lower() == "true"

    DATA_DIR: Path = Path(os.getenv("DEFENDHER_DATA_DIR", str(BASE_DIR / "data")))
    MODELS_DIR: Path = Path(os.getenv("DEFENDHER_MODELS_DIR", str(BASE_DIR / "models")))
    DB_PATH: Path = Path(os.getenv("DEFENDHER_DB_PATH", str(BASE_DIR / "data" / "sos_alerts.db")))

    # Camera / Vision settings
    CAMERA_SOURCE: str = os.getenv("DEFENDHER_CAMERA_SOURCE", "0")
    FRAME_WIDTH: int = int(os.getenv("DEFENDHER_FRAME_WIDTH", "640"))
    FRAME_HEIGHT: int = int(os.getenv("DEFENDHER_FRAME_HEIGHT", "480"))
    TARGET_FPS: float = float(os.getenv("DEFENDHER_TARGET_FPS", "12.0"))

    # Model settings
    YOLO_MODEL: str = os.getenv("DEFENDHER_YOLO_MODEL", "yolo11s.pt")
    PERSON_CONF_THRESHOLD: float = float(os.getenv("DEFENDHER_PERSON_CONF", "0.45"))
    THREAT_CONF_THRESHOLD: float = float(os.getenv("DEFENDHER_THREAT_CONF", "0.50"))
    FACE_CONF_THRESHOLD: float = float(os.getenv("DEFENDHER_FACE_CONF", "0.60"))
    GENDER_MODEL_ID: str = os.getenv("DEFENDHER_GENDER_MODEL", "rizvandwiki/gender-classification-2")
    GENDER_MIN_CONFIDENCE: float = float(os.getenv("DEFENDHER_GENDER_MIN_CONF", "0.60"))

    # Alerting & temporal smoothing
    SOS_CONFIRM_FRAMES: int = int(os.getenv("DEFENDHER_SOS_CONFIRM_FRAMES", "3"))
    ALERT_COOLDOWN_SECONDS: float = float(os.getenv("DEFENDHER_ALERT_COOLDOWN", "15.0"))
    LONE_WOMAN_MIN_MALES: int = int(os.getenv("DEFENDHER_LONE_WOMAN_MIN_MALES", "2"))
    LONE_WOMAN_CONFIRM_SECONDS: float = float(os.getenv("DEFENDHER_LONE_WOMAN_CONFIRM_SEC", "5.0"))

    # Default location fallback (Kochi, Kerala)
    DEFAULT_LAT: float = float(os.getenv("DEFENDHER_DEFAULT_LAT", "9.9312"))
    DEFAULT_LNG: float = float(os.getenv("DEFENDHER_DEFAULT_LNG", "76.2673"))
    DEFAULT_LOCATION_LABEL: str = os.getenv("DEFENDHER_DEFAULT_LOCATION", "Kochi, Kerala")

    # Skip background camera worker during unit tests
    DISABLE_VISION_WORKER: bool = os.getenv("DEFENDHER_DISABLE_VISION", "false").lower() == "true"
