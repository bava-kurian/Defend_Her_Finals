"""Flask route blueprints for DefendHer."""

from defendher.routes.api import api_bp
from defendher.routes.pages import pages_bp

__all__ = ["api_bp", "pages_bp"]
