"""
Downloads the two face models (about 37 MB in total) into the `models` folder.

Run once:   python download_models.py
"""
import os
import sys
import urllib.request

from face_engine import DETECTOR_FILE, RECOGNIZER_FILE

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# (file name, minimum believable size in bytes, list of mirrors to try in order)
MODELS = [
    (
        DETECTOR_FILE,
        100_000,
        [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + DETECTOR_FILE,
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/" + DETECTOR_FILE,
        ],
    ),
    (
        RECOGNIZER_FILE,
        10_000_000,
        [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/" + RECOGNIZER_FILE,
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/" + RECOGNIZER_FILE,
        ],
    ),
]


def download(name, min_size, urls):
    target = os.path.join(MODEL_DIR, name)
    if os.path.exists(target) and os.path.getsize(target) >= min_size:
        print(f"[ok]   {name} already downloaded")
        return True
    for url in urls:
        try:
            print(f"[....] {name}  <-  {url}")
            urllib.request.urlretrieve(url, target)
            if os.path.getsize(target) >= min_size:
                print(f"[ok]   {name} ({os.path.getsize(target) / 1_000_000:.1f} MB)")
                return True
            print("       file is too small (not the real model), trying the next link")
        except Exception as exc:  # noqa: BLE001 - show any network problem and try the next link
            print(f"       failed: {exc}")
    if os.path.exists(target):
        os.remove(target)
    return False


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    ok = all([download(name, size, urls) for name, size, urls in MODELS])
    if ok:
        print("\nAll models are ready. You can start the app.")
        return 0
    print("\nCould not download everything. Open the links below in your browser,")
    print(f"save the files into this folder, and run this script again:\n  {MODEL_DIR}\n")
    for name, _, urls in MODELS:
        print(f"  {name}\n    {urls[0]}\n    {urls[1]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
