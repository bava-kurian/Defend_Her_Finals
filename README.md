# DefendHer

AI-powered women's safety surveillance, SOS hand-gesture recognition, and emergency response platform.

## Upgrades & Architecture

### Computer Vision Pipeline (`defendher/vision/`)
- **Person Tracking & Threat Detection (`detector.py`)**: Upgraded from YOLOv5s to **YOLO11** (`yolo11s.pt` via `ultralytics`) with **ByteTrack** multi-object tracking (`track_id` persistence) and weapon/threat detection (`knife`, `scissors`, `baseball bat`).
- **Face-First Gender Classification (`gender.py`)**: Replaced full-body Caffe CNN inference with a two-stage pipeline: **OpenCV YuNet** (`face_detection_yunet_2023mar.onnx`) detects faces inside upper-body regions, followed by a batched **Vision Transformer** (`rizvandwiki/gender-classification-2`) with per-`track_id` EMA probability smoothing.
- **Invariant SOS Gesture Recognition (`gesture.py`)**: Upgraded to **MediaPipe Tasks `HandLandmarker`** (up to 4 hands) using palm-scale-normalized distances and joint flexion angles that are invariant to rotation, distance, and left/right handedness.
- **Temporal Confirmation & Cooldowns (`tracker.py`)**: Requires multi-frame confirmation before firing alerts (`SOS Gesture`, `Lone Woman Risk`, `Armed Threat`) and suppresses duplicate database writes during cooldown windows.
- **Single Producer-Consumer Worker (`pipeline.py`)**: Runs capture and inference in one background thread so `/video_feed` and `/events` share state without frame stealing, with automatic standby mode when no physical camera is attached.

### Web UI & Pages (`defendher/templates/`, `defendher/static/`)
- **Live Surveillance Monitor (`/`)**: Real-time annotated video stream, FPS/camera HUD, live male/female/tracked KPI counters, tracked person roster, SSE event timeline, and manual SOS trigger.
- **SOS Command Dashboard (`/sos_dashboard`)**: Live Chart.js distribution doughnut, interactive Leaflet.js incident map plotted from SQLite coordinates, category/status filters, and alert acknowledgement/resolution actions.
- **Mobile Safety Companion (`/mobile_view`)**: Mobile-first SOS beacon with browser GPS capture, one-tap calling, and recent alert feed.
- **Emergency Contacts (`/emergency_contacts`)**: Full create/call/delete contact management backed by SQLite.
- **Safety Hotspots (`/hotspots`)**: Full-screen interactive Leaflet radar map synced with incident list.

## Project Structure

```
Defend_Her_Finals/
├── defendher/
│   ├── __init__.py          # Flask app factory
│   ├── config.py            # Environment configuration
│   ├── db.py                # SQLite schema & queries
│   ├── routes/              # Page & REST/SSE blueprints
│   ├── vision/              # YOLO11, YuNet, ViT-Gender, MediaPipe HandLandmarker
│   ├── templates/           # Jinja2 templates (shared dark tactical layout)
│   └── static/              # Modular CSS & JS
├── scripts/
│   ├── init_db.py           # Initialize database tables & default contacts
│   └── seed_db.py           # Seed sample geolocated SOS alerts
├── tests/                   # Unit & integration pytest suite
├── pyproject.toml
├── requirements.txt
└── run.py                   # Entrypoint
```

## Setup & Usage

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python scripts/init_db.py
python scripts/seed_db.py   # Optional sample alerts for dashboard & map
python run.py
```

Open `http://localhost:5000` in your browser.

### Environment Variables
- `DEFENDHER_CAMERA_SOURCE`: Webcam index (`0`) or video/RTSP path (default `0`).
- `DEFENDHER_YOLO_MODEL`: `yolo11s.pt` (default, higher accuracy) or `yolo11n.pt` (faster CPU).
- `DEFENDHER_PORT`: Server port (default `5000`).
- `DEFENDHER_DISABLE_VISION`: Set `true` to start the web server without camera capture.

## Testing

```bash
pytest -v
```
