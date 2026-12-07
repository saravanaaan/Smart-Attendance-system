import sqlite3

from flask import current_app, g
from werkzeug.security import generate_password_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS teachers (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS students (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no       TEXT UNIQUE NOT NULL,
    name          TEXT NOT NULL,
    department    TEXT,
    face_data     BLOB            -- filled in stage 2 (face registration)
);

CREATE TABLE IF NOT EXISTS sessions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    teacher_id    INTEGER NOT NULL REFERENCES teachers(id),
    subject       TEXT NOT NULL,
    class_name    TEXT,
    started_at    INTEGER NOT NULL,   -- unix time (seconds)
    expires_at    INTEGER NOT NULL,   -- started_at + 5 minutes
    closed_at     INTEGER,
    status        TEXT NOT NULL DEFAULT 'open',   -- 'open' or 'closed'
    secret        TEXT NOT NULL       -- used in stage 3 for the rotating classroom code
);

-- every check-in attempt that did not end in "present" (shown to the teacher, used for lock-out)
CREATE TABLE IF NOT EXISTS attempts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER NOT NULL REFERENCES sessions(id),
    roll_no       TEXT,
    ip            TEXT,
    reason        TEXT NOT NULL,      -- face_mismatch, liveness_failed, ...
    detail        TEXT,
    at            INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS attendance (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER NOT NULL REFERENCES sessions(id),
    student_id    INTEGER NOT NULL REFERENCES students(id),
    marked_at     INTEGER NOT NULL,
    UNIQUE (session_id, student_id)   -- a student can be marked only once per session
);
"""


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
    return g.db


def close_db(exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Create tables and the default teacher account if they do not exist."""
    db = get_db()
    db.executescript(SCHEMA)
    username = current_app.config["DEFAULT_TEACHER_USERNAME"]
    exists = db.execute("SELECT 1 FROM teachers WHERE username = ?", (username,)).fetchone()
    if not exists:
        db.execute(
            "INSERT INTO teachers (username, password_hash) VALUES (?, ?)",
            (username, generate_password_hash(current_app.config["DEFAULT_TEACHER_PASSWORD"])),
        )
    db.commit()
