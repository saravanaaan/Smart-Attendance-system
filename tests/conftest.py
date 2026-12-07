import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import create_app, join_code  # noqa: E402
from db import get_db  # noqa: E402
from helpers import FrameEngine, photo  # noqa: E402


@pytest.fixture()
def app(tmp_path):
    app = create_app({
        "TESTING": True,
        "DATABASE": str(tmp_path / "test.db"),
        "MODEL_DIR": str(tmp_path / "no_models_here"),
        "FACE_SAMPLE_CONSISTENCY": 0.8,
    })
    app.extensions["face_engine"] = FrameEngine()
    return app


@pytest.fixture()
def teacher(app):
    c = app.test_client()
    c.post("/login", data={"username": "teacher", "password": "teacher123"})
    return c


@pytest.fixture()
def student(app):
    return app.test_client()            # not logged in, like a real student's browser


@pytest.fixture()
def classroom(teacher, app):
    """Two students with faces registered, and an open session. Returns the class code to type in."""
    for roll, name, level in (("R1", "Arun", 100), ("R2", "Meena", 200)):
        teacher.post("/students/register", data={"roll_no": roll, "name": name})
        teacher.post(f"/students/{roll}/face", json={"images": [photo(level)] * 5})
    teacher.post("/session/start", data={"subject": "DSA", "class_name": "III CSE"})
    with app.app_context():
        secret = get_db().execute("SELECT secret FROM sessions WHERE id = 1").fetchone()[0]
    return join_code(secret)
