import io
import os
import sys
import time

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import create_app  # noqa: E402
from db import get_db  # noqa: E402


@pytest.fixture()
def app(tmp_path):
    return create_app({"TESTING": True, "DATABASE": str(tmp_path / "test.db")})


@pytest.fixture()
def client(app):
    return app.test_client()


def login(client):
    return client.post("/login", data={"username": "teacher", "password": "teacher123"},
                       follow_redirects=True)


def test_pages_need_login(client):
    for url in ("/dashboard", "/students", "/students/register"):
        resp = client.get(url)
        assert resp.status_code == 302 and "/login" in resp.headers["Location"]


def test_login_wrong_and_right(client):
    bad = client.post("/login", data={"username": "teacher", "password": "nope"})
    assert b"Wrong username or password" in bad.data
    assert b"Start attendance" in login(client).data


def test_register_student_and_duplicate(client):
    login(client)
    client.post("/students/register", data={"roll_no": "23cse001", "name": "Arun", "department": "CSE"})
    page = client.get("/students")
    assert b"23CSE001" in page.data and b"Arun" in page.data
    dup = client.post("/students/register", data={"roll_no": "23CSE001", "name": "Other"})
    assert b"already registered" in dup.data


def test_id_card_qr_decodes_to_roll_number(client):
    login(client)
    client.post("/students/register", data={"roll_no": "23CSE002", "name": "Meena", "department": "CSE"})
    resp = client.get("/students/23CSE002/card.png")
    assert resp.status_code == 200 and resp.mimetype == "image/png"
    img = cv2.imdecode(np.frombuffer(resp.data, np.uint8), cv2.IMREAD_GRAYSCALE)
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
    assert text == "23CSE002"
    assert client.get("/students/NOPE/card.png").status_code == 404


def test_start_close_and_only_one_open_session(client, app):
    login(client)
    client.post("/session/start", data={"subject": "DSA", "class_name": "III CSE"})
    page = client.get("/dashboard")
    assert b"Attendance is OPEN" in page.data
    second = client.post("/session/start", data={"subject": "OS"}, follow_redirects=True)
    assert b"already open" in second.data
    client.post("/session/1/close")
    assert b"Attendance is OPEN" not in client.get("/dashboard").data


def test_session_closes_itself_after_five_minutes(client, app):
    login(client)
    client.post("/session/start", data={"subject": "DSA"})
    with app.app_context():
        db = get_db()
        # pretend it was started 6 minutes ago
        db.execute("UPDATE sessions SET started_at = ?, expires_at = ? WHERE id = 1",
                   (int(time.time()) - 360, int(time.time()) - 60))
        db.commit()
    assert b"Attendance is OPEN" not in client.get("/dashboard").data
    with app.app_context():
        assert get_db().execute("SELECT status FROM sessions WHERE id = 1").fetchone()[0] == "closed"


def test_session_length_is_five_minutes(client, app):
    login(client)
    client.post("/session/start", data={"subject": "DSA"})
    with app.app_context():
        row = get_db().execute("SELECT started_at, expires_at FROM sessions WHERE id = 1").fetchone()
    assert row["expires_at"] - row["started_at"] == 300


def test_excel_report_present_and_absent(client, app):
    login(client)
    for roll, name in (("23CSE001", "Arun"), ("23CSE002", "Meena")):
        client.post("/students/register", data={"roll_no": roll, "name": name, "department": "CSE"})
    client.post("/session/start", data={"subject": "DSA", "class_name": "III CSE"})
    with app.app_context():
        db = get_db()
        db.execute("INSERT INTO attendance (session_id, student_id, marked_at) VALUES (1, 1, ?)",
                   (int(time.time()),))
        db.commit()
    client.post("/session/1/close")
    resp = client.get("/session/1/report.xlsx")
    assert resp.status_code == 200
    ws = load_workbook(io.BytesIO(resp.data)).active
    rows = [[c.value for c in r] for r in ws.iter_rows()]
    flat = [v for r in rows for v in r]
    assert "Present" in flat and "Absent" in flat
    assert ["Present", 1] in [r[:2] for r in rows]
    assert ["Absent", 1] in [r[:2] for r in rows]


def test_attendance_not_duplicated_in_same_session(app):
    with app.app_context():
        db = get_db()
        db.execute("INSERT INTO students (roll_no, name) VALUES ('R1', 'A')")
        db.execute("INSERT INTO sessions (teacher_id, subject, started_at, expires_at, secret) "
                   "VALUES (1, 'X', 0, 300, 's')")
        db.execute("INSERT INTO attendance (session_id, student_id, marked_at) VALUES (1, 1, 5)")
        import sqlite3
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO attendance (session_id, student_id, marked_at) VALUES (1, 1, 9)")
