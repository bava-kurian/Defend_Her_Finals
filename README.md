<div align="center">

# DefendHer

**Real-time AI women's safety surveillance, Signal-for-Help gesture recognition, and geospatial SOS response platform.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1%2B-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11%20%2B%20ByteTrack-FF2D55?style=for-the-badge)](https://docs.ultralytics.com/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-HandLandmarker-0097A7?style=for-the-badge)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

[Overview](#overview) •
[Architecture](#architecture) •
[Upgrades (v1 → v2)](#what-changed-v1--v2) •
[Quick Start](#quick-start) •
[API & Config](#api--configuration)

</div>

---

## Overview

**DefendHer** pairs multi-stage computer vision with a live command dashboard and mobile safety companion to detect distress signals and high-risk environments early:

- **Signal-for-Help Recognition** — Detects the international tucked-thumb closed-fist SOS gesture across up to 4 hands simultaneously, independent of hand rotation, distance, or left/right handedness.
- **Face-First Gender & Surroundings Analysis** — Tracks individuals persistently across frames and detects **Lone Woman Risk** scenarios (e.g., 1 woman surrounded by multiple men over a sustained window).
- **Armed Threat Detection** — Flags high-risk objects (`knife`, `scissors`, `baseball bat`) in real time.
- **Live Command & Geospatial Radar** — Streams annotated video over MJPEG, pushes instant telemetry via Server-Sent Events (SSE), and plots geolocated incidents on an interactive **Leaflet.js** map.
- **Mobile Companion & Trusted Contacts** — One-tap GPS SOS beacon and SQLite-backed emergency contacts management.

---

## Architecture

```mermaid
flowchart LR
    Cam["Camera / Video Stream<br/>(Single Worker Thread)"] --> YOLO["YOLO11 + ByteTrack<br/>Persons & Threat Objects"]
    YOLO --> YuNet["OpenCV YuNet<br/>Upper-Body Face Detection"]
    YuNet --> ViT["ViT Gender Classifier<br/>+ Per-Track EMA Smoothing"]
    Cam --> MP["MediaPipe HandLandmarker<br/>Invariant SOS Geometry"]
    ViT --> Monitor["SafetyEventMonitor<br/>Temporal Confirm & Cooldown"]
    YOLO --> Monitor
    MP --> Monitor
    Monitor --> DB[("SQLite<br/>sos_alerts & contacts")]
    Monitor --> Stream["/video_feed (MJPEG)<br/>& /events (SSE)"]
    DB --> Dash["SOS Command Dashboard<br/>Chart.js + Leaflet Map"]
    Mobile["Mobile Companion<br/>GPS SOS + Contacts"] --> DB
```

---

## What Changed (v1 → v2)

| Capability | Legacy v1 | DefendHer v2.0 |
| :--- | :--- | :--- |
| **Person & Object Detection** | YOLOv5s via `torch.hub` | **YOLO11** (`yolo11s.pt`) + **ByteTrack** persistent IDs + weapon/threat classes |
| **Gender Classification** | 2015 Caffe CNN on **full-body** crops | **YuNet** face localization → **ViT** (`rizvandwiki/gender-classification-2`) on padded face crops + per-track EMA |
| **SOS Gesture Detection** | 1-hand `mp.solutions`, fragile `y`/`x` checks | **MediaPipe Tasks `HandLandmarker`** (4 hands), rotation/scale/handedness-invariant geometry |
| **Alert Reliability** | Fired duplicate DB rows every frame in two threads | Sliding-window confirmation, sustained-duration checks, cooldown deduplication, single worker thread |
| **Dashboard & Map** | External dead Koyeb `<iframe>` + fake `setTimeout` alert | Live `/api/alerts` sync, status workflow (`Active` → `Acknowledged` → `Resolved`), **Leaflet.js** hotspot map |
| **Codebase & Tests** | Single `defendher_v5.py` script + tracked `.caffemodel`/`.pt`/`.db` | Modular `defendher/` package, `scripts/`, and automated `pytest` suite |

---

## Explore Details

<details>
<summary><strong>1. AI Models & Safety Rules (<code>defendher/vision/</code>)</strong></summary>

| Component | Module | Model / Algorithm | Purpose |
| :--- | :--- | :--- | :--- |
| Scene Detector | `detector.py` | `yolo11s.pt` + ByteTrack | Tracks `person` IDs and detects `knife`, `scissors`, `baseball bat` |
| Face Detector | `gender.py` | `opencv/face_detection_yunet` (`2023mar.onnx`) | Locates faces inside each tracked person's upper-body region |
| Gender Classifier | `gender.py` | `rizvandwiki/gender-classification-2` (ViT) | Batched face-crop classification with per-`track_id` EMA smoothing |
| Gesture Detector | `gesture.py` | `hand_landmarker.task` (MediaPipe Tasks) | Evaluates finger flexion angles & tucked-thumb palm ratios across up to 4 hands |
| Temporal Monitor | `tracker.py` | `SafetyEventMonitor` | Confirms gestures over N frames, lone-woman risk over T seconds, and deduplicates alerts |

</details>

<details>
<summary><strong>2. Web Views & Interactive Features</strong></summary>

- **`/` — Live Surveillance Monitor**: Annotated MJPEG feed, live FPS & threat-level HUD, tracked person pills (`#id Gender Confidence`), pause/resume controls, SSE timeline, and manual SOS trigger with browser GPS.
- **`/sos_dashboard` — SOS Command Dashboard**: Live KPI tiles, Chart.js category doughnut, category & status filter pills, inline `Ack` / `Resolve` buttons, and an embedded interactive Leaflet.js hotspot map.
- **`/mobile_view` — Mobile Safety Companion**: Mobile-first SOS beacon with live GPS lock indicator, quick-call primary contact button, and recent alert stream.
- **`/emergency_contacts` — Contacts Manager**: Add, call (`tel:`), and remove trusted emergency contacts stored in SQLite.
- **`/hotspots` — Full-Screen Hotspot Radar**: Severity-coded map markers synced with clickable incident cards and GPS centering.

</details>

<details>
<summary><strong>3. REST & SSE API Reference</strong></summary>

| Method & Path | Description |
| :--- | :--- |
| `GET /video_feed` | Multipart MJPEG stream of the annotated surveillance feed |
| `GET /events` | Server-Sent Events (SSE) stream with live counts, detections, and SOS alerts |
| `GET /api/status` | Snapshot JSON of the latest `FrameState` telemetry |
| `GET /api/alerts` | Filterable alert list (`?category=...&status=...&limit=...`) + aggregated summary |
| `PATCH /api/alerts/<id>/status` | Update alert status (`active`, `acknowledged`, `resolved`) |
| `POST /trigger_user_sos` | Trigger a manual/mobile SOS alert with optional GPS coordinates |
| `POST /log_sos_location` | Attach or update GPS coordinates for an alert |
| `GET /api/hotspots` | Geolocated alert markers for Leaflet maps |
| `GET, POST /api/contacts` | List or create trusted emergency contacts |
| `DELETE /api/contacts/<id>` | Delete an emergency contact |

</details>

<details>
<summary><strong>4. Project Structure</strong></summary>

```text
Defend_Her_Finals/
├── defendher/
│   ├── __init__.py          # Flask app factory (create_app)
│   ├── config.py            # Environment-driven configuration
│   ├── db.py                # SQLite schema, migrations & queries
│   ├── routes/
│   │   ├── pages.py         # HTML page routes
│   │   └── api.py           # REST, MJPEG & SSE endpoints
│   ├── vision/
│   │   ├── detector.py      # YOLO11 + ByteTrack person & threat detector
│   │   ├── gender.py        # YuNet + ViT gender classifier + EMA memory
│   │   ├── gesture.py       # Invariant MediaPipe HandLandmarker SOS detector
│   │   ├── tracker.py       # Temporal confirmation & cooldown monitor
│   │   └── pipeline.py      # Background capture/inference worker & HUD renderer
│   ├── templates/           # Jinja2 templates (dark tactical layout + System Guide modal)
│   └── static/              # Modular CSS & JS
├── scripts/
│   ├── init_db.py           # Initialize SQLite tables & default contacts
│   └── seed_db.py           # Seed sample geolocated SOS alerts
├── tests/                   # Automated pytest unit & integration tests
├── pyproject.toml
├── requirements.txt
└── run.py                   # Server entrypoint
```

</details>

---

## Quick Start

```bash
# 1. Create & activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Initialize database (and optionally seed sample alerts for map/dashboard)
python scripts/init_db.py
python scripts/seed_db.py

# 4. Start the server
python run.py
```

Open **`http://localhost:5000`** in your browser. Model weights (`yolo11s.pt`, YuNet ONNX, ViT gender classifier, and `hand_landmarker.task`) are downloaded automatically on first camera run into `models/` and the Hugging Face cache.

> **No webcam attached?** DefendHer automatically enters **Standby Mode** without crashing, keeping the dashboard, hotspot map, mobile SOS companion, and contacts fully interactive.

---

## API & Configuration

<details>
<summary><strong>Environment Variables</strong></summary>

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DEFENDHER_CAMERA_SOURCE` | `0` | Webcam index (`0`, `1`, …) or video/RTSP stream path |
| `DEFENDHER_YOLO_MODEL` | `yolo11s.pt` | `yolo11s.pt` (higher accuracy) or `yolo11n.pt` (faster on CPU) |
| `DEFENDHER_PORT` | `5000` | HTTP server port |
| `DEFENDHER_SOS_CONFIRM_FRAMES` | `3` | Consecutive/windowed frames required to confirm an SOS gesture |
| `DEFENDHER_ALERT_COOLDOWN` | `15.0` | Seconds before the same alert category can re-fire |
| `DEFENDHER_LONE_WOMAN_MIN_MALES` | `2` | Minimum male count alongside 1 female to flag elevated risk |
| `DEFENDHER_DISABLE_VISION` | `false` | Set `true` to run the web app without starting the vision worker |

</details>

## Testing

```bash
pytest -v
```
