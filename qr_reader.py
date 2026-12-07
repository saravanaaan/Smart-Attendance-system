"""Reads the QR code on a student's ID card from a webcam picture."""
import cv2


def _detectors():
    found = []
    # The "Aruco" QR reader is more accurate on tilted / blurry webcam pictures
    if hasattr(cv2, "QRCodeDetectorAruco"):
        found.append(cv2.QRCodeDetectorAruco())
    found.append(cv2.QRCodeDetector())
    return found


def decode_qr(img):
    """Return the text inside the QR code in `img`, or "" if none can be read."""
    if img is None or img.size == 0:
        return ""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    variants = [
        img,
        gray,
        cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC),   # small QR codes
        cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray),         # uneven light
    ]
    for detector in _detectors():
        for variant in variants:
            try:
                text, _, _ = detector.detectAndDecode(variant)
            except cv2.error:
                continue
            if text:
                return text.strip()
    return ""
