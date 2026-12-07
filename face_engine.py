"""
Face detection + face recognition using two small models from the OpenCV model zoo:

  * YuNet  - finds faces in a picture
  * SFace  - turns a face into a list of 128 numbers (an "embedding")

Two pictures of the SAME person give embeddings that point in almost the same
direction (cosine similarity close to 1). Different people give a low similarity.
"""
import os
from collections import namedtuple

import cv2
import numpy as np

DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"

# status is one of: "ok", "no_face", "multiple_faces", "too_small", "bad_image"
#
# yaw is how far the head is turned: about 0 when looking straight at the camera,
# positive when the person turns to THEIR left, negative when they turn to THEIR right.
FaceResult = namedtuple("FaceResult", ["status", "embedding", "yaw"], defaults=[None])

STATUS_MESSAGES = {
    "ok": "Face captured.",
    "no_face": "No face found. Look straight at the camera with good light.",
    "multiple_faces": "More than one face is visible. Only the student should be in the picture.",
    "too_small": "Face is too far from the camera. Move closer.",
    "bad_image": "The picture could not be read.",
}


def decode_image(data: bytes):
    """Bytes of a JPEG/PNG -> OpenCV image (or None)."""
    if not data:
        return None
    try:
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def normalize(vec):
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def similarity(a, b):
    """Cosine similarity of two embeddings (both are stored normalized)."""
    return float(np.dot(normalize(a), normalize(b)))


def embedding_to_bytes(vec):
    return normalize(vec).astype(np.float32).tobytes()


def embedding_from_bytes(blob):
    return np.frombuffer(blob, dtype=np.float32).copy()


class FaceEngine:
    def __init__(self, model_dir, min_face_width=70):
        self.model_dir = model_dir
        self.min_face_width = min_face_width
        self._detector = None
        self._recognizer = None

    # -- model files -------------------------------------------------------
    @property
    def detector_path(self):
        return os.path.join(self.model_dir, DETECTOR_FILE)

    @property
    def recognizer_path(self):
        return os.path.join(self.model_dir, RECOGNIZER_FILE)

    def models_present(self):
        return os.path.exists(self.detector_path) and os.path.exists(self.recognizer_path)

    def _load(self):
        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(
                self.detector_path, "", (320, 320), 0.85, 0.3, 5000
            )
            self._recognizer = cv2.FaceRecognizerSF.create(self.recognizer_path, "")

    # -- main function -----------------------------------------------------
    def extract(self, img):
        """Find the one face in `img` and return FaceResult(status, embedding)."""
        if img is None or img.size == 0:
            return FaceResult("bad_image", None)
        self._load()

        # Work on a picture at most 640 px wide: faster, and sizes are consistent.
        h, w = img.shape[:2]
        if w > 640:
            scale = 640.0 / w
            img = cv2.resize(img, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(img)
        if faces is None or len(faces) == 0:
            return FaceResult("no_face", None)

        # sort by face width, biggest first
        faces = sorted(faces, key=lambda f: f[2], reverse=True)
        biggest = faces[0]
        if len(faces) > 1 and faces[1][2] >= 0.5 * biggest[2]:
            return FaceResult("multiple_faces", None)
        if biggest[2] < self.min_face_width:
            return FaceResult("too_small", None)

        aligned = self._recognizer.alignCrop(img, biggest)
        feature = self._recognizer.feature(aligned)
        return FaceResult("ok", normalize(feature), head_yaw(biggest))


def head_yaw(face_row):
    """Estimate how far the head is turned from the 5 face landmarks that YuNet returns.

    YuNet row = [x, y, w, h, right_eye(x,y), left_eye(x,y), nose(x,y), mouth corners..., score].
    "right eye" is the person's right eye, which appears on the LEFT side of the camera picture.
    When the person turns their head to their left, the nose moves towards the picture's right
    side, away from the middle of the two eyes. We measure that shift in "eye distances", so the
    number does not depend on how close the person sits to the camera.
    """
    right_eye_x, left_eye_x, nose_x = float(face_row[4]), float(face_row[6]), float(face_row[8])
    eye_distance = left_eye_x - right_eye_x
    if eye_distance < 5:            # eyes too close together to measure (or face upside down)
        return None
    return (nose_x - (right_eye_x + left_eye_x) / 2.0) / eye_distance
