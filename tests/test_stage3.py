"""Stage 3 behaviour (ID card + face check-in), using the stage 4 flow: join -> challenge -> mark."""
import io
import time

import numpy as np
import pytest
from openpyxl import load_workbook

from db import get_db
from helpers import FrameEngine, card_frame, check_in, face_frame, to_data_url
from qr_reader import decode_qr


def present_count(app):
    with app.app_context():
        return get_db().execute("SELECT COUNT(*) FROM attendance").fetchone()[0]


# ------------------------------------------------------------------ QR reading

def test_qr_reader_reads_the_roll_number():
    assert decode_qr(card_frame("23CSE045")) == "23CSE045"


def test_qr_reader_returns_nothing_when_there_is_no_qr():
    assert decode_qr(np.full((480, 640, 3), 120, dtype=np.uint8)) == ""
    assert decode_qr(None) == ""


# ------------------------------------------------------------------ join / scan

def test_checkin_page_is_public(student):
    assert student.get("/checkin").status_code == 200


def test_join_with_right_and_wrong_code(student, classroom):
    good = student.post("/checkin/join", json={"code": classroom})
    assert good.status_code == 200 and good.json["subject"] == "DSA" and good.json["seconds_left"] > 200
    assert good.json["token"]
    assert student.post("/checkin/join", json={"code": "000000"}).status_code == 404
    assert student.post("/checkin/join", json={"code": "abc"}).status_code == 404
    assert student.post("/checkin/join", json={}).status_code == 404


def test_scan_reads_card_and_names_the_student(student, classroom):
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    resp = student.post("/checkin/scan", json={"token": token, "image": to_data_url(card_frame("R1"))})
    assert resp.json["ok"] is True and resp.json["name"] == "Arun" and resp.json["roll_no"] == "R1"


def test_scan_without_qr_says_keep_trying(student, classroom):
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    blank = to_data_url(np.full((480, 640, 3), 120, dtype=np.uint8))
    assert student.post("/checkin/scan", json={"token": token, "image": blank}).json == {"ok": False, "found": False}


def test_scan_of_unknown_card(student, classroom):
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    resp = student.post("/checkin/scan", json={"token": token, "image": to_data_url(card_frame("NOBODY"))})
    assert resp.json["found"] is True and resp.json["ok"] is False


def test_scan_needs_a_valid_token(student, classroom):
    resp = student.post("/checkin/scan", json={"token": "1.2.3", "image": to_data_url(card_frame("R1"))})
    assert resp.status_code == 404 and resp.json["expired"] is True


# ------------------------------------------------------------------ marking

def test_matching_face_and_card_marks_present(student, classroom, app):
    resp, _ = check_in(student, classroom, "R1", level=100)
    assert resp.status_code == 200 and resp.json["ok"] and not resp.json["already"]
    assert "Arun" in resp.json["message"]
    assert present_count(app) == 1


def test_second_attempt_is_not_counted_twice(student, classroom, app):
    check_in(student, classroom, "R1", 100)
    again, _ = check_in(student, classroom, "R1", 100)
    assert again.json["ok"] and again.json["already"]
    assert present_count(app) == 1


def test_wrong_face_for_the_card_is_rejected(student, classroom, app):
    """Meena's face (level 200) held up with Arun's ID card (R1)."""
    resp, _ = check_in(student, classroom, "R1", level=200)
    assert resp.status_code == 403 and "does not match" in resp.json["message"]
    assert present_count(app) == 0


def test_each_student_can_mark_their_own_attendance(student, classroom, app):
    assert check_in(student, classroom, "R1", 100)[0].json["ok"]
    assert check_in(student, classroom, "R2", 200)[0].json["ok"]
    assert present_count(app) == 2


def test_unreadable_card_is_rejected(student, classroom, app):
    blank = np.full((480, 640, 3), 120, dtype=np.uint8)
    resp, _ = check_in(student, classroom, id_frame=blank)
    assert resp.status_code == 422 and "ID card" in resp.json["message"]
    assert present_count(app) == 0


def test_student_without_registered_face(student, teacher, classroom, app):
    teacher.post("/students/register", data={"roll_no": "R3", "name": "Kavin"})
    resp, _ = check_in(student, classroom, "R3", 100)
    assert resp.status_code == 409 and "not registered" in resp.json["message"]


def test_no_face_in_camera_pictures(student, classroom, app):
    resp, _ = check_in(student, classroom, "R1", level=0)          # black picture = nobody there
    assert resp.status_code == 422 and "No face" in resp.json["message"]
    assert present_count(app) == 0


def test_wrong_class_code_cannot_join(student, classroom):
    assert student.post("/checkin/join", json={"code": "123456"}).status_code == 404


def test_cannot_mark_after_the_session_closed(student, teacher, classroom, app):
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    teacher.post("/session/1/close")
    resp = student.post("/checkin/challenge", json={"token": token})
    assert resp.status_code == 404 and resp.json["expired"] is True
    assert present_count(app) == 0


def test_cannot_mark_after_five_minutes(student, classroom, app):
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    with app.app_context():
        db = get_db()
        db.execute("UPDATE sessions SET expires_at = ? WHERE id = 1", (int(time.time()) - 1,))
        db.commit()
    assert student.post("/checkin/challenge", json={"token": token}).status_code == 404
    assert present_count(app) == 0


def test_missing_face_models(student, classroom, app):
    app.extensions["face_engine"] = FrameEngine(ready=False)
    resp, _ = check_in(student, classroom, "R1", 100)
    assert resp.status_code == 503


def test_too_few_pictures(student, classroom):
    resp, _ = check_in(student, classroom, "R1", frames=[face_frame(100)] * 2)
    assert resp.status_code == 400


# ------------------------------------------------------------------ teacher side

def test_live_feed_shows_who_is_present(student, teacher, classroom):
    check_in(student, classroom, "R1", 100)
    data = teacher.get("/session/1/live").json
    assert data["status"] == "open" and data["present"] == 1 and data["total"] == 2
    assert data["recent"][0]["name"] == "Arun" and 0 < data["remaining"] <= 300


def test_live_feed_needs_teacher_login(student, classroom):
    assert student.get("/session/1/live").status_code == 302


def test_dashboard_shows_class_code(teacher, classroom):
    page = teacher.get("/dashboard")
    assert b"codeBox" in page.data and b"/checkin" in page.data


def test_report_lists_marked_student_as_present(student, teacher, classroom):
    check_in(student, classroom, "R1", 100)
    teacher.post("/session/1/close")
    ws = load_workbook(io.BytesIO(teacher.get("/session/1/report.xlsx").data))["Attendance"]
    rows = {r[0].value: r[3].value for r in ws.iter_rows(min_row=6, max_row=7)}
    assert rows == {"R1": "Present", "R2": "Absent"}
