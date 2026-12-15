"""SQLite database helpers and schema management for DefendHer."""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

COORD_PATTERN = re.compile(r"(-?\d+(?:\.\d+)?)\s*,\s*(?:Lng:\s*)?(-?\d+(?:\.\d+)?)", re.IGNORECASE)
LAT_LNG_LABEL_PATTERN = re.compile(
    r"Lat:\s*(-?\d+(?:\.\d+)?).*?Lng:\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE
)


def parse_coordinates(location: str | None) -> tuple[float | None, float | None]:
    """Extract numeric (latitude, longitude) from a location string when present."""
    if not location:
        return None, None
    match = LAT_LNG_LABEL_PATTERN.search(location) or COORD_PATTERN.search(location)
    if not match:
        return None, None
    try:
        lat = float(match.group(1))
        lng = float(match.group(2))
    except ValueError:
        return None, None
    if -90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0:
        return lat, lng
    return None, None


def categorize_alert(details: str) -> str:
    """Map an alert detail string to a normalized category."""
    text = (details or "").lower()
    if "gesture" in text:
        return "SOS Gesture"
    if "lone" in text:
        return "Lone Woman Risk"
    if "armed" in text or "weapon" in text or "knife" in text:
        return "Armed Threat"
    if "user" in text or "manual" in text:
        return "User SOS"
    return "Other"


def infer_severity(category: str) -> str:
    """Return severity level for an alert category."""
    if category in {"Armed Threat", "SOS Gesture", "User SOS"}:
        return "critical"
    if category == "Lone Woman Risk":
        return "high"
    return "medium"


@contextmanager
def get_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row factory enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | str) -> None:
    """Initialize required tables and migrate legacy columns if needed."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sos_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'Other',
                details TEXT NOT NULL,
                location TEXT,
                latitude REAL,
                longitude REAL,
                severity TEXT NOT NULL DEFAULT 'high',
                status TEXT NOT NULL DEFAULT 'active',
                male_count INTEGER DEFAULT 0,
                female_count INTEGER DEFAULT 0
            )
            """
        )
        # Ensure columns exist on legacy sos_alerts tables
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(sos_alerts)").fetchall()
        }
        migrations = {
            "category": "ALTER TABLE sos_alerts ADD COLUMN category TEXT NOT NULL DEFAULT 'Other'",
            "latitude": "ALTER TABLE sos_alerts ADD COLUMN latitude REAL",
            "longitude": "ALTER TABLE sos_alerts ADD COLUMN longitude REAL",
            "severity": "ALTER TABLE sos_alerts ADD COLUMN severity TEXT NOT NULL DEFAULT 'high'",
            "status": "ALTER TABLE sos_alerts ADD COLUMN status TEXT NOT NULL DEFAULT 'active'",
            "male_count": "ALTER TABLE sos_alerts ADD COLUMN male_count INTEGER DEFAULT 0",
            "female_count": "ALTER TABLE sos_alerts ADD COLUMN female_count INTEGER DEFAULT 0",
        }
        for col, ddl in migrations.items():
            if col not in existing_cols:
                conn.execute(ddl)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                location TEXT NOT NULL DEFAULT 'Kochi, Kerala'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS emergency_contacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL DEFAULT 1,
                name TEXT NOT NULL,
                phone TEXT NOT NULL,
                relationship TEXT NOT NULL DEFAULT 'Family',
                location TEXT NOT NULL DEFAULT 'Kochi, Kerala',
                created_at TEXT NOT NULL
            )
            """
        )

        # Seed default user and contacts if empty
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if user_count == 0:
            conn.execute(
                "INSERT INTO users (id, name, location) VALUES (1, ?, ?)",
                ("Andria Jacob Toms", "Kochi, Kerala"),
            )

        contact_count = conn.execute("SELECT COUNT(*) FROM emergency_contacts").fetchone()[0]
        if contact_count == 0:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.executemany(
                """
                INSERT INTO emergency_contacts (user_id, name, phone, relationship, location, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (1, "Jacob Toms", "+91 98470 11223", "Father", "Kochi, Kerala", now),
                    (1, "Mary Toms", "+91 98470 44556", "Mother", "Kochi, Kerala", now),
                    (1, "Andrew Toms", "+91 98470 77889", "Brother", "Ernakulam, Kerala", now),
                ],
            )


def insert_sos_alert(
    db_path: Path | str,
    details: str,
    location: str | None = None,
    timestamp: str | None = None,
    category: str | None = None,
    severity: str | None = None,
    male_count: int = 0,
    female_count: int = 0,
    latitude: float | None = None,
    longitude: float | None = None,
) -> dict[str, Any]:
    """Insert a new SOS alert record and return it as a dictionary."""
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cat = category or categorize_alert(details)
    sev = severity or infer_severity(cat)
    lat, lng = latitude, longitude
    if lat is None or lng is None:
        parsed_lat, parsed_lng = parse_coordinates(location)
        lat = lat if lat is not None else parsed_lat
        lng = lng if lng is not None else parsed_lng

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO sos_alerts
                (timestamp, category, details, location, latitude, longitude, severity, status, male_count, female_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (ts, cat, details, location, lat, lng, sev, male_count, female_count),
        )
        alert_id = cur.lastrowid
        row = conn.execute("SELECT * FROM sos_alerts WHERE id = ?", (alert_id,)).fetchone()
    return dict(row)


def list_alerts(
    db_path: Path | str,
    limit: int = 100,
    category: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """Return recent SOS alerts ordered newest-first."""
    clauses: list[str] = []
    params: list[Any] = []
    if category and category != "all":
        clauses.append("category = ?")
        params.append(category)
    if status and status != "all":
        clauses.append("status = ?")
        params.append(status)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM sos_alerts {where_sql} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
    return [dict(r) for r in rows]


def get_alert_summary(db_path: Path | str) -> dict[str, Any]:
    """Return aggregated counts by category and status."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT category, status FROM sos_alerts").fetchall()

    counts = {
        "SOS Gesture": 0,
        "Lone Woman Risk": 0,
        "Armed Threat": 0,
        "User SOS": 0,
        "Other": 0,
    }
    status_counts = {"active": 0, "acknowledged": 0, "resolved": 0}
    for row in rows:
        cat = row["category"] if row["category"] in counts else "Other"
        counts[cat] += 1
        st = row["status"] if row["status"] in status_counts else "active"
        status_counts[st] += 1

    return {
        "total": len(rows),
        "by_category": counts,
        "by_status": status_counts,
    }


def update_alert_location(db_path: Path | str, alert_id: int | None, lat: float, lng: float) -> bool:
    """Update the coordinates of a specific alert or the most recent alert."""
    loc_text = f"Lat: {lat:.6f}, Lng: {lng:.6f}"
    with get_connection(db_path) as conn:
        if alert_id is not None:
            cur = conn.execute(
                "UPDATE sos_alerts SET location = ?, latitude = ?, longitude = ? WHERE id = ?",
                (loc_text, lat, lng, alert_id),
            )
            return cur.rowcount > 0
        row = conn.execute("SELECT id FROM sos_alerts ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return False
        conn.execute(
            "UPDATE sos_alerts SET location = ?, latitude = ?, longitude = ? WHERE id = ?",
            (loc_text, lat, lng, row["id"]),
        )
        return True


def update_alert_status(db_path: Path | str, alert_id: int, status: str) -> dict[str, Any] | None:
    """Update status ('active', 'acknowledged', 'resolved') for an alert."""
    if status not in {"active", "acknowledged", "resolved"}:
        raise ValueError(f"Invalid status: {status}")
    with get_connection(db_path) as conn:
        cur = conn.execute("UPDATE sos_alerts SET status = ? WHERE id = ?", (status, alert_id))
        if cur.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM sos_alerts WHERE id = ?", (alert_id,)).fetchone()
    return dict(row)


def list_contacts(db_path: Path | str, user_id: int = 1) -> list[dict[str, Any]]:
    """Return emergency contacts for a user."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM emergency_contacts WHERE user_id = ? ORDER BY id ASC",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def add_contact(
    db_path: Path | str,
    name: str,
    phone: str,
    relationship: str = "Family",
    location: str = "Kochi, Kerala",
    user_id: int = 1,
) -> dict[str, Any]:
    """Create a new emergency contact."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO emergency_contacts (user_id, name, phone, relationship, location, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, name.strip(), phone.strip(), relationship.strip(), location.strip(), now),
        )
        row = conn.execute(
            "SELECT * FROM emergency_contacts WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
    return dict(row)


def delete_contact(db_path: Path | str, contact_id: int) -> bool:
    """Delete an emergency contact by ID."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM emergency_contacts WHERE id = ?", (contact_id,))
        return cur.rowcount > 0


def get_user(db_path: Path | str, user_id: int = 1) -> dict[str, Any] | None:
    """Fetch user profile."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None
