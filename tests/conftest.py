"""Shared pytest fixtures for DefendHer tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from defendher import create_app
from defendher.config import Config


@pytest.fixture()
def app(tmp_path: Path):
    cfg = Config(
        DB_PATH=tmp_path / "test_sos.db",
        DATA_DIR=tmp_path,
        MODELS_DIR=tmp_path / "models",
        DISABLE_VISION_WORKER=True,
    )
    application = create_app(cfg)
    application.config["TESTING"] = True
    return application


@pytest.fixture()
def client(app):
    return app.test_client()
