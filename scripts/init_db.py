"""Database initialization utility for DefendHer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defendher.config import Config
from defendher.db import init_db


def main() -> None:
    cfg = Config()
    init_db(cfg.DB_PATH)
    print(f"Initialized database at {cfg.DB_PATH}")


if __name__ == "__main__":
    main()
