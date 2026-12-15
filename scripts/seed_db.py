"""Seed sample SOS alerts around Kochi/Kerala for dashboard & hotspot testing."""

from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defendher.config import Config
from defendher.db import init_db, insert_sos_alert

SAMPLE_EVENTS = [
    ("SOS Gesture Detected (Signal for Help held)", "SOS Gesture", "critical"),
    ("Lone Woman Risk: 1 female with 3 males detected", "Lone Woman Risk", "high"),
    ("Armed Threat: knife detected near person", "Armed Threat", "critical"),
    ("User Triggered SOS via Mobile Companion", "User SOS", "critical"),
    ("Lone Woman Risk: solo female in low-traffic zone", "Lone Woman Risk", "high"),
]

SAMPLE_HUBS = [
    (9.9312, 76.2673, "Ernakulam Junction"),
    (9.9674, 76.2861, "MG Road Metro"),
    (10.0159, 76.3419, "Kakkanad Infopark"),
    (9.9816, 76.2999, "Kaloor Bus Stand"),
    (9.9658, 76.2421, "Fort Kochi Ferry"),
]


def seed(num_entries: int = 24) -> None:
    cfg = Config()
    init_db(cfg.DB_PATH)
    now = datetime.now()
    for i in range(num_entries):
        details, category, severity = random.choice(SAMPLE_EVENTS)
        base_lat, base_lng, hub = random.choice(SAMPLE_HUBS)
        lat = round(base_lat + random.uniform(-0.012, 0.012), 6)
        lng = round(base_lng + random.uniform(-0.012, 0.012), 6)
        ts = (now - timedelta(minutes=i * random.randint(12, 45))).strftime("%Y-%m-%d %H:%M:%S")
        insert_sos_alert(
            cfg.DB_PATH,
            details=f"{details} — {hub}",
            location=f"Lat: {lat}, Lng: {lng}",
            timestamp=ts,
            category=category,
            severity=severity,
            latitude=lat,
            longitude=lng,
            male_count=random.randint(0, 3),
            female_count=random.randint(1, 2),
        )
    print(f"Seeded {num_entries} SOS alerts into {cfg.DB_PATH}")


if __name__ == "__main__":
    seed()
