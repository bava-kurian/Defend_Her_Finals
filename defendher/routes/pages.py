"""HTML page routes for DefendHer."""

from __future__ import annotations

from flask import Blueprint, current_app, render_template

from defendher.db import get_alert_summary, get_user, list_alerts, list_contacts

pages_bp = Blueprint("pages", __name__)


@pages_bp.route("/")
def index():
    return render_template("index.html", active_page="monitor")


@pages_bp.route("/sos_dashboard")
def sos_dashboard():
    db_path = current_app.config["DB_PATH"]
    alerts = list_alerts(db_path, limit=100)
    summary = get_alert_summary(db_path)
    cats = summary["by_category"]
    return render_template(
        "sos_dashboard.html",
        active_page="dashboard",
        alerts=alerts,
        summary=summary,
        gesture_sos=cats["SOS Gesture"],
        lone_women_sos=cats["Lone Woman Risk"],
        armed_sos=cats["Armed Threat"],
        user_sos=cats["User SOS"],
        other=cats["Other"],
    )


@pages_bp.route("/mobile_view")
def mobile_view():
    db_path = current_app.config["DB_PATH"]
    user = get_user(db_path, 1)
    alerts = list_alerts(db_path, limit=25)
    contacts = list_contacts(db_path, 1)
    return render_template(
        "mobile_view.html",
        active_page="mobile",
        user=user,
        alerts=alerts,
        contacts=contacts,
    )


@pages_bp.route("/emergency_contacts")
@pages_bp.route("/emergency_contact.html")
def emergency_contacts():
    db_path = current_app.config["DB_PATH"]
    user = get_user(db_path, 1)
    contacts = list_contacts(db_path, 1)
    return render_template(
        "emergency_contact.html",
        active_page="contacts",
        user=user,
        contacts=contacts,
    )


@pages_bp.route("/hotspots")
@pages_bp.route("/hotspot.html")
def hotspots():
    db_path = current_app.config["DB_PATH"]
    user = get_user(db_path, 1)
    alerts = list_alerts(db_path, limit=100)
    return render_template(
        "hotspot.html",
        active_page="hotspots",
        user=user,
        alerts=alerts,
    )
