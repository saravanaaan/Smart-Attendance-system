import base64
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import create_app  # noqa: E402
from db import get_db  # noqa: E402
from face_engine import (FaceEngine, FaceResult, embedding_from_bytes,  # noqa: E402
                         embedding_to_bytes, normalize, similarity)


class FakeEngine:
    """Stands in for the real face models. Each grey level in a test photo is a 'person'."""

    def __init__(self, ready=True):
        self.ready = ready

    def models_present(self):
        return self.ready

    def extract(self, img):
        if img is None:
            return FaceResult("bad_image", None)
        level = float(img.mean())
        if level < 10:                      # black picture = nobody in front of the camera
            return FaceResult("no_face", None)
        rng = np.random.RandomState(int(round(level / 10)))
        return FaceResult("ok", normalize(rng.randn(128)))


def photo(level):
    """A fake webcam photo (solid grey) as a data URL."""
    img = np.full((240, 320, 3), level, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


@pytest.fixture()
def app(tmp_path):
    app = create_app({
        "TESTING": True,
        "DATABASE": str(tmp_path / "test.db"),
        "MODEL_DIR": str(tmp_path / "no_models_here"),
        "FACE_SAMPLE_CONSISTENCY": 0.8,
    })
    app.extensions["face_engine"] = FakeEngine()
    return app


@pytest.fixture()
def client(app):
    c = app.test_client()
    c.post("/login", data={"username": "teacher", "password": "teacher123"})
    return c


def add_student(client, roll, name):
    client.post("/students/register", data={"roll_no": roll, "name": name, "department": "CSE"})


def send_photos(client, roll, levels):
    return client.post(f"/students/{roll}/face", json={"images": [photo(v) for v in levels]})


def face_bytes(app, roll):
    with app.app_context():
        return get_db().execute("SELECT face_data FROM students WHERE roll_no = ?", (roll,)).fetchone()[0]


def test_register_student_goes_to_face_page(client):
    resp = client.post("/students/register", data={"roll_no": "r1", "name": "Arun"})
    assert resp.status_code == 302 and resp.headers["Location"].endswith("/students/R1/face")
    page = client.get("/students/R1/face")
    assert page.status_code == 200 and b"Arun" in page.data and b"Capture 5 photos" in page.data


def test_face_page_needs_login_and_known_student(app):
    anonymous = app.test_client()
    assert anonymous.get("/students/R1/face").status_code == 302
    logged_in = app.test_client()
    logged_in.post("/login", data={"username": "teacher", "password": "teacher123"})
    assert logged_in.get("/students/NOPE/face").status_code == 404


def test_good_photos_save_a_face(client, app):
    add_student(client, "R1", "Arun")
    resp = send_photos(client, "R1", [100] * 5)
    assert resp.status_code == 200 and resp.json["ok"] is True
    blob = face_bytes(app, "R1")
    assert blob is not None and len(blob) == 128 * 4          # 128 float32 numbers
    assert b"Registered" in client.get("/students").data


def test_no_face_in_photos_is_rejected(client, app):
    add_student(client, "R1", "Arun")
    resp = send_photos(client, "R1", [0] * 5)
    assert resp.status_code == 422 and "No face found" in resp.json["message"]
    assert face_bytes(app, "R1") is None


def test_too_few_usable_photos(client):
    add_student(client, "R1", "Arun")
    resp = send_photos(client, "R1", [100, 100, 0, 0, 0])
    assert resp.status_code == 422 and "Only 2" in resp.json["message"]


def test_photos_of_different_people_are_rejected(client, app):
    add_student(client, "R1", "Arun")
    resp = send_photos(client, "R1", [50, 100, 150, 200, 250])
    assert resp.status_code == 422 and "same person" in resp.json["message"]
    assert face_bytes(app, "R1") is None


def test_same_face_cannot_be_registered_for_two_students(client, app):
    add_student(client, "R1", "Arun")
    add_student(client, "R2", "Meena")
    assert send_photos(client, "R1", [100] * 5).status_code == 200
    clash = send_photos(client, "R2", [100] * 5)
    assert clash.status_code == 409 and "Arun" in clash.json["message"]
    assert face_bytes(app, "R2") is None
    assert send_photos(client, "R2", [200] * 5).status_code == 200      # a different face is fine


def test_student_can_redo_their_own_face(client):
    add_student(client, "R1", "Arun")
    assert send_photos(client, "R1", [100] * 5).status_code == 200
    assert send_photos(client, "R1", [100] * 5).status_code == 200


def test_bad_requests(client):
    add_student(client, "R1", "Arun")
    assert client.post("/students/R1/face", json={}).status_code == 400
    assert client.post("/students/R1/face", json={"images": []}).status_code == 400
    garbage = client.post("/students/R1/face", json={"images": ["data:image/jpeg;base64,@@@"] * 5})
    assert garbage.status_code == 422


def test_missing_models_show_clear_message(app):
    app.extensions["face_engine"] = FakeEngine(ready=False)
    c = app.test_client()
    c.post("/login", data={"username": "teacher", "password": "teacher123"})
    add_student(c, "R1", "Arun")
    assert b"download_models.py" in c.get("/students/R1/face").data
    resp = send_photos(c, "R1", [100] * 5)
    assert resp.status_code == 503 and "download_models.py" in resp.json["message"]


def test_real_engine_reports_missing_models(tmp_path):
    engine = FaceEngine(str(tmp_path))
    assert engine.models_present() is False


def test_embedding_helpers():
    a = normalize(np.arange(1, 129))
    assert abs(np.linalg.norm(a) - 1) < 1e-5
    assert abs(similarity(a, a) - 1) < 1e-5
    assert similarity(a, -a) < -0.99
    assert len(embedding_to_bytes(a)) == 512
    assert np.allclose(embedding_from_bytes(embedding_to_bytes(a)), a)
