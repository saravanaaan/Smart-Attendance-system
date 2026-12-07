import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Used to sign the login cookie. Change it before showing the project to anyone.
SECRET_KEY = os.environ.get("SECRET_KEY", "change-this-secret-key")

# SQLite database file (created automatically on first run)
DATABASE = os.path.join(BASE_DIR, "attendance.db")

# How long one attendance session stays open
SESSION_MINUTES = 5

# ---- Face recognition settings ----
# Folder that holds the two face model files (see download_models.py)
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Two faces count as the SAME person when their cosine similarity is at least this.
# 0.363 is the value recommended by the SFace model authors. Higher = stricter.
FACE_MATCH_THRESHOLD = 0.363

# While registering, each photo must be at least this similar to the average of all photos
FACE_SAMPLE_CONSISTENCY = 0.45

# Minimum number of good photos needed to register a face
MIN_FACE_SAMPLES = 3

# Faces narrower than this many pixels (after resizing to 640 wide) are rejected as "too far"
MIN_FACE_WIDTH = 70

# Largest request the server accepts (the webcam photos are sent in one request)
MAX_CONTENT_LENGTH = 12 * 1024 * 1024

# ---- Stage 4: anti-proxy settings ----
# The class code shown on the teacher's screen changes this often (seconds).
# A student's code is accepted if it is the current one or the one before it.
CODE_STEP_SECONDS = 30

# After typing a correct code the student has this long to finish the check-in.
CHECKIN_TOKEN_SECONDS = 180

# Liveness: the student must turn their head the way the server asks (left or right).
FRONTAL_MAX_YAW = 0.12      # "looking straight" means |yaw| is at most this
TURN_MIN_YAW = 0.15         # "turned" means yaw is at least this far in the asked direction
CHALLENGE_SECONDS = 60      # time allowed to finish the head turn after the challenge is given
SAME_PERSON_MIN = 0.25      # the turned face must still look like the straight face (cosine)

# Too many failed face / liveness attempts from one device in one session lock that device.
MAX_FAILED_ATTEMPTS = 5

# Optional: only allow check-in from these networks (e.g. the college Wi-Fi).
# Example: ["192.168.1.0/24"]. Leave empty to allow everywhere (needed for a demo on localhost).
ALLOWED_NETWORKS = []

# Default teacher account created on first run (change the password!)
DEFAULT_TEACHER_USERNAME = "teacher"
DEFAULT_TEACHER_PASSWORD = "teacher123"
