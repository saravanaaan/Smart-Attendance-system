"""Stage 4: anti-proxy checks."""
import io
import time

import numpy as np
from openpyxl import load_workbook

from app import (find_session_by_code, join_code, make_challenge, make_token, read_challenge,
                 session_from_token, ip_allowed)
from db import get_db
from face_engine import head_yaw
from helpers import card_frame, check_in, face_frame, to_data_url

OTHER_IP = "10.9.8.7"


def session_row(app):
    with app.app_context():
        return dict(get_db().execute("SELECT * FROM sessions WHERE id = 1").fetchone())


def present_count(app):
    with app.app_context():
        return get_db().execute("SELECT COUNT(*) FROM attendance").fetchone()[0]


def attempts(app):
    with app.app_context():
        return [dict(r) for r in get_db().execute("SELECT * FROM attempts ORDER BY id").fetchall()]


# ------------------------------------------------- 1. the class code changes by itself

def test_code_changes_every_30_seconds():
    t = 1_000_000 * 30            # start of a time window
    assert join_code("secret", now=t) == join_code("secret", now=t + 29)
    assert join_code("secret", now=t) != join_code("secret", now=t + 30)
    assert join_code("secret", now=t) != join_code("other-secret", now=t)
    assert len(join_code("secret", now=t)) == 6


def test_current_and_previous_code_work_but_older_ones_do_not(app, classroom):
    sess = session_row(app)
    now = time.time()
    with app.app_context():
        db = get_db()
        assert find_session_by_code(db, join_code(sess["secret"], now=now), now=now)["id"] == 1
        assert find_session_by_code(db, join_code(sess["secret"], now=now, back=1), now=now)["id"] == 1
        assert find_session_by_code(db, join_code(sess["secret"], now=now, back=2), now=now) is None


def test_dashboard_feed_shows_the_current_code(teacher, classroom):
    data = teacher.get("/session/1/live").json
    assert len(data["code"]) == 6 and 1 <= data["code_left"] <= 30


# ------------------------------------------------- 2. the check-in token

def test_token_cannot_be_forged_or_moved_to_another_device(student, classroom):
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    image = to_data_url(card_frame("R1"))
    forged = token[:-1] + ("0" if token[-1] != "0" else "1")
    assert student.post("/checkin/scan", json={"token": forged, "image": image}).status_code == 404
    assert student.post("/checkin/scan", json={"token": "garbage", "image": image}).status_code == 404
    # the real token, but used from a different device (different IP address)
    other = student.post("/checkin/scan", json={"token": token, "image": image},
                         environ_overrides={"REMOTE_ADDR": OTHER_IP})
    assert other.status_code == 404 and other.json["expired"] is True
    assert student.post("/checkin/scan", json={"token": token, "image": image}).json["ok"] is True


def test_token_expires(app, classroom):
    sess = session_row(app)
    now = int(time.time())
    token = make_token(sess, "1.2.3.4", now)
    with app.app_context():
        db = get_db()
        assert session_from_token(db, token, "1.2.3.4", 180, now + 10) is not None
        assert session_from_token(db, token, "1.2.3.4", 180, now + 400) is None
        assert session_from_token(db, token, "9.9.9.9", 180, now + 10) is None


# ------------------------------------------------- 3. liveness: random head-turn challenge

def test_challenge_is_random_left_or_right(student, classroom):
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    seen = {student.post("/checkin/challenge", json={"token": token}).json["direction"] for _ in range(40)}
    assert seen == {"left", "right"}


def test_challenge_cannot_be_tampered_with(app, classroom):
    sess = session_row(app)
    direction, challenge = make_challenge(sess, "1.2.3.4", 60)
    assert read_challenge(sess, challenge, "1.2.3.4") == direction
    other = "right" if direction == "left" else "left"
    assert read_challenge(sess, challenge.replace(direction, other, 1), "1.2.3.4") is None
    assert read_challenge(sess, challenge, "9.9.9.9") is None                       # other device
    assert read_challenge(sess, challenge, "1.2.3.4", now=time.time() + 120) is None  # expired


def test_honest_student_who_turns_the_right_way_is_marked(student, classroom, app):
    for _ in range(4):                                  # works for both left and right challenges
        resp, info = check_in(student, classroom, "R1", 100)
        assert resp.json["ok"], resp.json
    assert present_count(app) == 1


def test_a_photo_that_does_not_move_is_rejected(student, classroom, app):
    """Someone holds up a photo of the student: the head never turns."""
    resp, info = check_in(student, classroom, "R1", 100, yaws=[0] * 9)
    assert resp.status_code == 403 and "Turn your head" in resp.json["message"]
    assert present_count(app) == 0
    assert attempts(app)[-1]["reason"] == "liveness_failed"


def test_turning_the_wrong_way_is_rejected(student, classroom, app):
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    ch = student.post("/checkin/challenge", json={"token": token}).json
    wrong = "right" if ch["direction"] == "left" else "left"
    s = 1 if wrong == "left" else -1
    frames = [face_frame(100, y) for y in (0, 0, 0, 0.3 * s, 0.32 * s, 0.3 * s, 0)]
    resp = student.post("/checkin/mark", json={
        "token": token, "challenge": ch["challenge"],
        "id_image": to_data_url(card_frame("R1")), "face_images": frames})
    assert resp.status_code == 403 and "other way" in resp.json["message"]
    assert present_count(app) == 0


def test_turn_before_looking_straight_is_rejected(student, classroom, app):
    """A pre-recorded clip that starts already turned, instead of reacting to the instruction."""
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    ch = student.post("/checkin/challenge", json={"token": token}).json
    s = 1 if ch["direction"] == "left" else -1
    frames = [face_frame(100, y) for y in (0.3 * s, 0.3 * s, 0.3 * s, 0, 0, 0)]
    resp = student.post("/checkin/mark", json={
        "token": token, "challenge": ch["challenge"],
        "id_image": to_data_url(card_frame("R1")), "face_images": frames})
    assert resp.status_code == 403 and "straight first" in resp.json["message"]


def test_a_different_person_turning_their_head_is_rejected(student, classroom, app):
    """Arun looks straight at the camera, then his friend Meena steps in and does the head turn."""
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    ch = student.post("/checkin/challenge", json={"token": token}).json
    s = 1 if ch["direction"] == "left" else -1
    frames = [face_frame(100, 0)] * 3 + [face_frame(200, y) for y in (0.3 * s, 0.32 * s, 0.3 * s)]
    resp = student.post("/checkin/mark", json={
        "token": token, "challenge": ch["challenge"],
        "id_image": to_data_url(card_frame("R1")), "face_images": frames})
    assert resp.status_code == 403 and "face changed" in resp.json["message"]
    assert present_count(app) == 0


def test_expired_or_missing_challenge_is_rejected(student, classroom):
    token = student.post("/checkin/join", json={"code": classroom}).json["token"]
    resp = student.post("/checkin/mark", json={
        "token": token, "challenge": "left.1.abc",
        "id_image": to_data_url(card_frame("R1")), "face_images": [face_frame(100)] * 4})
    assert resp.status_code == 422 and resp.json["retry"] is True


def test_head_yaw_from_landmarks():
    row = np.zeros(15)
    row[4], row[6] = 100, 160                      # the two eyes (picture-left eye first)
    row[8] = 130
    assert abs(head_yaw(row)) < 1e-6               # nose in the middle: looking straight
    row[8] = 145
    assert abs(head_yaw(row) - 0.25) < 1e-6        # nose moved to the picture's right: turned to own left
    row[8] = 115
    assert abs(head_yaw(row) + 0.25) < 1e-6
    row[6] = 102
    assert head_yaw(row) is None                   # eyes too close to measure


# ------------------------------------------------- 4. lock-out + rejected attempts log

def test_wrong_face_is_logged_for_the_teacher(student, teacher, classroom, app):
    check_in(student, classroom, "R1", level=200)
    assert [a["reason"] for a in attempts(app)] == ["face_mismatch"]
    feed = teacher.get("/session/1/live").json
    assert feed["rejected"][0]["roll_no"] == "R1" and "did not match" in feed["rejected"][0]["reason"]


def test_device_is_locked_after_too_many_failures(student, classroom, app):
    for _ in range(5):
        resp, _ = check_in(student, classroom, "R1", level=200)
        assert resp.status_code == 403
    locked, _ = check_in(student, classroom, "R1", level=100)          # even the right face is blocked now
    assert locked.status_code == 423 and locked.json["locked"] is True
    assert present_count(app) == 0
    # a different device (another student's phone) is not affected
    other, _ = check_in(student, classroom, "R2", level=200, ip=OTHER_IP)
    assert other.json["ok"] is True


def test_unreadable_card_does_not_count_towards_the_lockout(student, classroom):
    blank = np.full((480, 640, 3), 120, dtype=np.uint8)
    for _ in range(8):
        resp, _ = check_in(student, classroom, id_frame=blank)
        assert resp.status_code == 422
    assert check_in(student, classroom, "R1", 100)[0].json["ok"] is True


def test_rejected_attempts_are_in_the_excel_report(student, teacher, classroom):
    check_in(student, classroom, "R1", level=200)
    teacher.post("/session/1/close")
    wb = load_workbook(io.BytesIO(teacher.get("/session/1/report.xlsx").data))
    rows = [[c.value for c in r] for r in wb["Rejected attempts"].iter_rows(min_row=2)]
    assert rows and rows[0][1] == "R1" and "did not match" in rows[0][2]


# ------------------------------------------------- 5. optional network restriction

def test_network_check_helper():
    assert ip_allowed("8.8.8.8", [])                                   # no restriction set
    assert ip_allowed("192.168.1.20", ["192.168.1.0/24"])
    assert not ip_allowed("192.168.2.20", ["192.168.1.0/24"])
    assert not ip_allowed("not-an-ip", ["192.168.1.0/24"])
    assert ip_allowed("10.0.0.5", ["192.168.1.0/24", "10.0.0.0/8"])


def test_students_outside_the_college_network_are_blocked(student, classroom, app):
    app.config["ALLOWED_NETWORKS"] = ["192.168.1.0/24"]
    outside = student.post("/checkin/join", json={"code": classroom})
    assert outside.status_code == 403 and "Wi-Fi" in outside.json["message"]
    inside = student.post("/checkin/join", json={"code": classroom},
                          environ_overrides={"REMOTE_ADDR": "192.168.1.20"})
    assert inside.status_code == 200


# ------------------------------------------------- 6. delete student

def test_teacher_can_delete_a_student(student, teacher, classroom, app):
    check_in(student, classroom, "R1", 100)
    assert teacher.post("/students/R1/delete").status_code == 302
    with app.app_context():
        left = [r[0] for r in get_db().execute("SELECT roll_no FROM students").fetchall()]
    assert left == ["R2"]
    assert present_count(app) == 0                            # their attendance rows are removed too
    assert teacher.post("/students/NOPE/delete").status_code == 404
    assert student.post("/students/R2/delete").status_code == 302      # not logged in -> redirected to login
    assert b"Meena" in teacher.get("/students").data
