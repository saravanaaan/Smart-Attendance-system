"""
Quick check that face detection works on YOUR laptop, before using the web app.

    python check_face_setup.py

It opens the webcam, takes one picture, and tells you what it found.
"""
import cv2

import config
from face_engine import STATUS_MESSAGES, FaceEngine


def main():
    engine = FaceEngine(config.MODEL_DIR, config.MIN_FACE_WIDTH)
    if not engine.models_present():
        print("Model files are missing. Run:  python download_models.py")
        return 1
    print("Models found. Opening the webcam... look at the camera.")

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Could not open the webcam (is another app using it?).")
        return 1
    frame = None
    for _ in range(15):  # let the camera adjust its brightness
        ok, frame = cam.read()
    cam.release()
    if frame is None:
        print("The camera gave no picture.")
        return 1

    result = engine.extract(frame)
    print("Result:", result.status, "-", STATUS_MESSAGES[result.status])
    if result.embedding is not None:
        print("Face embedding size:", result.embedding.shape[0], "numbers  -> everything works.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
