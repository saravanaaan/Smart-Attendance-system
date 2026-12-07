# Smart Attendance System (Stage 4)

Face + ID card based attendance, marked inside a 5-minute session.

## Run it

```
python -m venv venv
venv\Scripts\activate          (Windows)   |   source venv/bin/activate   (Linux/Mac)
pip install -r requirements.txt
python download_models.py      (once: downloads the two face models, about 37 MB)
python check_face_setup.py     (optional: tests that the webcam + face detection work)
python app.py
```

Open http://127.0.0.1:5000 and log in with `teacher` / `teacher123`
(change this in `config.py`).

## What works in Stage 4 (anti-proxy checks)

| Check | What it stops |
|---|---|
| **Class code that changes every 30 seconds** (like an authenticator app) | A student far away being sent a code that was shown earlier |
| **Check-in token** (signed, 3 minutes, tied to the device's IP address) | Typing the code on one phone and finishing the check-in on another device |
| **Random head-turn challenge** ("turn to your LEFT / RIGHT", chosen by the server) | A photo or a screenshot of the student; a video that was prepared in advance |
| **Same person all the way** (the face that turns must be the face that matched the card) | Swapping people in the middle of the check |
| **Lock-out** after 5 failed face / liveness attempts from one device in one session | Trying again and again until it works |
| **Rejected attempts list** (dashboard + 2nd sheet of the Excel report) | Teacher can see who tried and failed |
| **Optional network check** (`ALLOWED_NETWORKS` in `config.py`) | Check-in from outside the college Wi-Fi |

Honest limits: nothing in software can *prove* a person is in the room. A friend can still
message the code to someone nearby, and a very good live video could fool the head-turn check.
The point is to make cheating hard, slow and visible to the teacher.

Settings you may want to tune are in `config.py` (see the "Stage 4" block). If the head-turn check
rejects real students, look at the "head turn measured" numbers on the failure message and
lower `TURN_MIN_YAW`.

Also new: teachers can delete a student (Students page).

## What works in Stage 3 (student check-in)

1. The teacher starts a session. The dashboard shows a 6-digit **class code** (changes every 30 seconds).
2. Students open `http://127.0.0.1:5000/checkin` (no login needed) and type the code.
3. The student shows the ID card to the camera. The server reads the QR code (roll number).
4. The student looks at the camera, then turns their head left or right as asked. Several pictures are taken, and the straight-on face is compared with the
   face saved for THAT roll number (cosine similarity, threshold in `config.py`).
5. If the card, the face and the session are all valid, attendance is marked (once per session).
6. The teacher's dashboard updates live (every 3 seconds) with the names marked present.

Rejected cases: wrong/expired class code, unreadable or unknown card, face that does not
match the card, student with no saved face, session already closed.

## What works in Stage 2

- Face registration: after a student is registered, the webcam takes 5 photos
  (straight, left, right, smiling, straight). The server finds the face in each photo
  (YuNet), converts it to 128 numbers (SFace), checks that all photos are the same person,
  and stores the average. Photos themselves are NOT saved.
- The same face cannot be registered under two different roll numbers.

## What works in Stage 1

- Teacher login
- Start attendance: the session stays open for 5 minutes and closes by itself
  (the teacher can also close it early)
- Register students and download a QR ID card for each (QR holds the roll number)
- Download an Excel report (Present / Absent with time) for every session
- Only one open session per teacher; a student can only be marked once per session

## Run the tests

```
pip install pytest
python -m pytest -q tests
```

## Coming next

- Ideas for later: read the printed text of the college's real ID card (OCR), deploy it on a
  college server with HTTPS, GPS location check, per-class student lists

## Files

- `app.py` - routes (login, sessions, students, report)
- `db.py` - SQLite tables
- `face_engine.py` - face detection and recognition (YuNet + SFace models)
- `qr_reader.py` - reads the QR code on the ID card
- `tests/helpers.py`, `tests/conftest.py` - fake face engine and shared test setup
- `download_models.py`, `check_face_setup.py` - setup helpers for the face models
- `config.py` - settings (session minutes, default login)
- `templates/`, `static/` - pages and styling
- `tests/` - automated tests
