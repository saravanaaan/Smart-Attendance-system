"""Shared helpers for the check-in tests (stages 3 and 4)."""
import base64
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import make_id_card_png  # noqa: E402
from face_engine import FaceResult, normalize  # noqa: E402


def to_data_url(img):
    ok, buf = cv2.imencode(".jpg", img)
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def photo(level):
    """A fake webcam photo (solid grey). The grey level stands for 'which person'."""
    return to_data_url(np.full((240, 320, 3), level, dtype=np.uint8))


def face_frame(level, yaw=0.0):
    """A fake webcam picture: centre = which person, top-left corner = how far the head is turned."""
    img = np.full((240, 320, 3), level, dtype=np.uint8)
    img[:30, :30] = int(round(128 + yaw * 100))
    return to_data_url(img)


def card_frame(roll, name="Test Student"):
    """A fake webcam picture that contains the student's printed ID card (QR code)."""
    card = cv2.imdecode(np.frombuffer(make_id_card_png(roll, name), np.uint8), cv2.IMREAD_COLOR)
    card = cv2.resize(card, None, fx=0.7, fy=0.7)
    bg = np.full((480, 640, 3), 120, dtype=np.uint8)
    h, w = card.shape[:2]
    bg[30:30 + h, 180:180 + w] = card
    return bg


class FrameEngine:
    """Stands in for the real face models, so the tests run anywhere without downloads."""

    def __init__(self, ready=True):
        self.ready = ready

    def models_present(self):
        return self.ready

    def extract(self, img):
        if img is None:
            return FaceResult("bad_image", None)
        level = float(img[100:140, 150:170].mean())
        if level < 10:                                   # black picture = nobody in front of the camera
            return FaceResult("no_face", None)
        rng = np.random.RandomState(int(round(level / 10)))
        yaw = (float(img[:20, :20].mean()) - 128) / 100
        return FaceResult("ok", normalize(rng.randn(128)), yaw)


def default_yaws(direction):
    """Straight, then a clear turn in the asked direction, then back: what an honest student does."""
    s = 1 if direction == "left" else -1
    return [0, 0, 0, 0.05 * s, 0.3 * s, 0.32 * s, 0.3 * s, 0.1 * s, 0]


def check_in(client, code, roll="R1", level=100, yaws=None, frames=None, id_frame=None,
             ip="127.0.0.1", direction_pick=None):
    """Run the whole student flow: join -> challenge -> mark. Returns (mark_response, details)."""
    env = {"environ_overrides": {"REMOTE_ADDR": ip}}
    token = client.post("/checkin/join", json={"code": code}, **env).json["token"]
    ch = client.post("/checkin/challenge", json={"token": token}, **env).json
    direction = direction_pick or ch["direction"]
    if frames is None:
        frames = [face_frame(level, y) for y in (yaws if yaws is not None else default_yaws(direction))]
    resp = client.post("/checkin/mark", json={
        "token": token,
        "challenge": ch["challenge"],
        "id_image": to_data_url(id_frame if id_frame is not None else card_frame(roll)),
        "face_images": frames,
    }, **env)
    return resp, {"token": token, "challenge": ch, "direction": ch["direction"]}
