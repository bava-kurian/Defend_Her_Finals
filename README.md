# DefendHer

AI-powered women's safety surveillance, SOS gesture recognition, and emergency response platform.

## Project Structure

```
Defend_Her_Finals/
├── defendher/
│   ├── __init__.py        # Flask application factory
│   ├── config.py          # Environment-driven configuration
│   ├── db.py              # SQLite schema & queries
│   ├── routes/            # Page and REST/SSE API blueprints
│   ├── vision/            # Computer vision & threat detection pipeline
│   ├── templates/         # Jinja2 HTML templates
│   └── static/            # CSS & client-side JavaScript
├── scripts/
│   ├── init_db.py         # Initialize SQLite database
│   └── seed_db.py         # Seed sample alerts for local testing
├── tests/                 # Automated pytest suite
├── pyproject.toml
├── requirements.txt
└── run.py                 # Application entrypoint
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/init_db.py
python scripts/seed_db.py
python run.py
```
