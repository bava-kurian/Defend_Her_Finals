"""API, video stream, and SSE telemetry routes for DefendHer."""

from __future__ import annotations

import json
import time

from flask import Blueprint, Response, current_app, jsonify, request

from defendher.db import (
    add_contact,
    delete_contact,
    get_alert_summary,
    insert_sos_alert,
    list_alerts,
    list_contacts,
    parse_coordinates,
    update_alert_location,
    update_alert_status,
)

api_bp = Blueprint("api", __name__)


@api_bp.route("/video_feed")
def video_feed():
    vision = current_app.extensions["vision"]

    def generate_video():
        while True:
            frame_bytes = vision.get_latest_jpeg()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
            time.sleep(0.08)

    return Response(
        generate_video(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@api_bp.route("/events")
def events():
    vision = current_app.extensions["vision"]

    def event_stream():
        while True:
            payload = vision.get_state()
            yield f"data: {json.dumps(payload)}\n\n"
            time.sleep(1.0)

    return Response(event_stream(), mimetype="text/event-stream")


@api_bp.route("/api/status")
def api_status():
    vision = current_app.extensions["vision"]
    return jsonify(vision.get_state())


@api_bp.route("/get_sos_alerts")
@api_bp.route("/api/alerts")
def get_sos_alerts():
    db_path = current_app.config["DB_PATH"]
    limit = min(int(request.args.get("limit", 100)), 500)
    category = request.args.get("category")
    status = request.args.get("status")
    alerts = list_alerts(db_path, limit=limit, category=category, status=status)
    summary = get_alert_summary(db_path)
    return jsonify({"alerts": alerts, "summary": summary})


@api_bp.route("/api/alerts/<int:alert_id>/status", methods=["PATCH", "POST"])
def change_alert_status(alert_id: int):
    db_path = current_app.config["DB_PATH"]
    data = request.get_json(silent=True) or {}
    status = data.get("status", "")
    try:
        updated = update_alert_status(db_path, alert_id, status)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if not updated:
        return jsonify({"error": "Alert not found"}), 404
    return jsonify({"alert": updated})


@api_bp.route("/trigger_user_sos", methods=["POST"])
def trigger_user_sos():
    db_path = current_app.config["DB_PATH"]
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id")
    if not user_id:
        return jsonify({"error": "User ID is required"}), 400

    location = data.get("location")
    lat = data.get("latitude")
    lng = data.get("longitude")
    if (lat is None or lng is None) and location:
        lat, lng = parse_coordinates(location)
    if lat is None or lng is None:
        lat = current_app.config["DEFAULT_LAT"]
        lng = current_app.config["DEFAULT_LNG"]
        location = location or f"Lat: {lat}, Lng: {lng}"

    details = data.get("details") or "User Triggered SOS via Mobile Companion"
    alert = insert_sos_alert(
        db_path,
        details=details,
        location=location,
        category="User SOS",
        severity="critical",
        latitude=float(lat),
        longitude=float(lng),
    )
    return jsonify({"message": "User SOS triggered successfully", "alert": alert}), 201


@api_bp.route("/log_sos_location", methods=["POST"])
def log_sos_location():
    db_path = current_app.config["DB_PATH"]
    data = request.get_json(silent=True) or {}
    loc = data.get("location") or {}
    lat = loc.get("latitude")
    lng = loc.get("longitude")
    alert_id = data.get("alert_id")
    if lat is None or lng is None:
        return jsonify({"error": "latitude and longitude are required"}), 400
    updated = update_alert_location(db_path, alert_id, float(lat), float(lng))
    return ("", 204) if updated else (jsonify({"error": "No alert found"}), 404)


@api_bp.route("/get_emergency_contact/<int:user_id>", methods=["GET"])
def get_emergency_contact(user_id: int):
    db_path = current_app.config["DB_PATH"]
    contacts = list_contacts(db_path, user_id=user_id)
    if not contacts:
        return jsonify({"error": "User has no emergency contacts"}), 404
    primary = contacts[0]
    return jsonify(
        {
            "emergency_contact": primary["name"],
            "emergency_number": primary["phone"],
            "contacts": contacts,
        }
    )


@api_bp.route("/api/contacts", methods=["GET", "POST"])
def api_contacts():
    db_path = current_app.config["DB_PATH"]
    user_id = int(request.args.get("user_id", 1))
    if request.method == "GET":
        return jsonify({"contacts": list_contacts(db_path, user_id=user_id)})

    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    phone = (data.get("phone") or "").strip()
    if not name or not phone:
        return jsonify({"error": "Name and phone number are required"}), 400
    contact = add_contact(
        db_path,
        name=name,
        phone=phone,
        relationship=data.get("relationship") or "Family",
        location=data.get("location") or "Kochi, Kerala",
        user_id=int(data.get("user_id", 1)),
    )
    return jsonify({"contact": contact}), 201


@api_bp.route("/api/contacts/<int:contact_id>", methods=["DELETE"])
def api_delete_contact(contact_id: int):
    db_path = current_app.config["DB_PATH"]
    if not delete_contact(db_path, contact_id):
        return jsonify({"error": "Contact not found"}), 404
    return jsonify({"deleted": True})


@api_bp.route("/api/hotspots")
def api_hotspots():
    db_path = current_app.config["DB_PATH"]
    alerts = list_alerts(db_path, limit=300)
    points = []
    for alert in alerts:
        lat = alert.get("latitude")
        lng = alert.get("longitude")
        if lat is None or lng is None:
            lat, lng = parse_coordinates(alert.get("location"))
        if lat is not None and lng is not None:
            points.append(
                {
                    "id": alert["id"],
                    "timestamp": alert["timestamp"],
                    "category": alert["category"],
                    "details": alert["details"],
                    "severity": alert["severity"],
                    "status": alert["status"],
                    "latitude": lat,
                    "longitude": lng,
                }
            )
    return jsonify(
        {
            "points": points,
            "default_center": {
                "latitude": current_app.config["DEFAULT_LAT"],
                "longitude": current_app.config["DEFAULT_LNG"],
            },
        }
    )
