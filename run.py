"""Entrypoint to launch the DefendHer server."""

from __future__ import annotations

from defendher import create_app
from defendher.config import Config


def main() -> None:
    cfg = Config()
    app = create_app(cfg)
    app.run(
        debug=cfg.DEBUG,
        threaded=True,
        host=cfg.HOST,
        port=cfg.PORT,
        use_reloader=False,
    )


if __name__ == "__main__":
    main()
