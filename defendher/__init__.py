"""DefendHer Flask application factory."""

from __future__ import annotations

from flask import Flask

from defendher.config import Config
from defendher.db import init_db
from defendher.routes import api_bp, pages_bp
from defendher.vision import VisionService


def create_app(config: Config | None = None) -> Flask:
    """Create and configure the DefendHer Flask application."""
    cfg = config or Config()
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config["SECRET_KEY"] = cfg.SECRET_KEY
    app.config["DB_PATH"] = cfg.DB_PATH
    app.config["DEFAULT_LAT"] = cfg.DEFAULT_LAT
    app.config["DEFAULT_LNG"] = cfg.DEFAULT_LNG
    app.config["DEFENDHER_CONFIG"] = cfg

    init_db(cfg.DB_PATH)

    vision = VisionService(cfg)
    app.extensions["vision"] = vision
    vision.start()

    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)

    return app
