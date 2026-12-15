"""Integration tests for SQLite persistence and Flask routes."""

from __future__ import annotations

from defendher.db import parse_coordinates


def test_parse_coordinates_formats():
    assert parse_coordinates("Lat: 9.9312, Lng: 76.2673") == (9.9312, 76.2673)
    assert parse_coordinates("19.029774, 71.554509") == (19.029774, 71.554509)
    assert parse_coordinates("Unknown") == (None, None)
    assert parse_coordinates(None) == (None, None)


def test_pages_render_ok(client):
    for route in ("/", "/sos_dashboard", "/mobile_view", "/emergency_contacts", "/hotspots"):
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"


def test_sos_alert_and_location_flow(client):
    resp = client.post(
        "/trigger_user_sos",
        json={"user_id": 1, "location": "Lat: 9.9674, Lng: 76.2861"},
    )
    assert resp.status_code == 201
    alert = resp.get_json()["alert"]
    assert alert["category"] == "User SOS"
    assert alert["latitude"] == 9.9674

    # Update location
    loc_resp = client.post(
        "/log_sos_location",
        json={"alert_id": alert["id"], "location": {"latitude": 10.0159, "longitude": 76.3419}},
    )
    assert loc_resp.status_code == 204

    # Update status
    status_resp = client.patch(
        f"/api/alerts/{alert['id']}/status",
        json={"status": "acknowledged"},
    )
    assert status_resp.status_code == 200
    assert status_resp.get_json()["alert"]["status"] == "acknowledged"

    # Hotspots includes the updated coordinates
    hotspots = client.get("/api/hotspots").get_json()
    assert len(hotspots["points"]) == 1
    assert hotspots["points"][0]["latitude"] == 10.0159


def test_contacts_crud_flow(client):
    initial = client.get("/api/contacts").get_json()["contacts"]
    assert len(initial) >= 3

    created = client.post(
        "/api/contacts",
        json={
            "name": "Meera Nair",
            "phone": "+91 98950 12345",
            "relationship": "Friend",
            "location": "Kakkanad, Kochi",
        },
    )
    assert created.status_code == 201
    contact_id = created.get_json()["contact"]["id"]

    legacy = client.get("/get_emergency_contact/1")
    assert legacy.status_code == 200
    assert "emergency_contact" in legacy.get_json()

    deleted = client.delete(f"/api/contacts/{contact_id}")
    assert deleted.status_code == 200
    assert deleted.get_json()["deleted"] is True
