import base64
import hashlib
import hmac
import io
import ipaddress
import secrets
import sqlite3
import time
from datetime import datetime
from functools import wraps

import cv2
import numpy as np
from flask import (Flask, abort, flash, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from openpyxl import Workbook
from openpyxl.styles import Font
from werkzeug.security import check_password_hash

import config
from db import close_db, get_db, init_db
from face_engine import (STATUS_MESSAGES, FaceEngine, decode_image,
                         embedding_from_bytes, embedding_to_bytes, normalize,
                         similarity)
from qr_reader import decode_qr


# ---------------------------------------------------------------- helpers

def fmt_time(ts):
    """Unix time -> readable local time."""
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%d-%b-%Y %I:%M:%S %p")


def close_expired_sessions(db):
    """Any open session whose 5 minutes are over is closed automatically."""
    db.execute(
        "UPDATE sessions SET status = 'closed', closed_at = expires_at "
        "WHERE status = 'open' AND expires_at <= ?",
        (int(time.time()),),
    )
    db.commit()


REASON_LABELS = {
    "face_mismatch": "Face did not match the ID card",
    "liveness_failed": "Failed the head-turn (live person) check",
    "no_clear_face": "No clear face in the pictures",
}
# only these count towards the lock-out (an unreadable QR code is not suspicious by itself)
LOCKOUT_REASONS = ("face_mismatch", "liveness_failed")


def _sign(secret, text):
    """Keyed hash (HMAC): nobody can create a valid value without knowing the session secret."""
    return hmac.new(secret.encode(), text.encode(), hashlib.sha256).hexdigest()


def join_code(secret, step=30, now=None, back=0):
    """6-digit class code. It is calculated from the session secret and the current time window,
    so it changes by itself every `step` seconds (like the code in an authenticator app).
    back=1 gives the previous window's code."""
    window = int((time.time() if now is None else now) // step) - back
    return f"{int(_sign(secret, f'code:{window}')[:10], 16) % 1_000_000:06d}"


def code_seconds_left(step=30, now=None):
    return step - int((time.time() if now is None else now) % step)


def find_session_by_code(db, code, step=30, now=None):
    """The open, not-yet-expired session whose current (or previous) class code is `code`."""
    code = (code or "").strip()
    if len(code) != 6 or not code.isdigit():
        return None
    now = time.time() if now is None else now
    rows = db.execute(
        "SELECT * FROM sessions WHERE status = 'open' AND expires_at > ?", (int(now),)
    ).fetchall()
    for row in rows:
        for back in (0, 1):
            if hmac.compare_digest(code, join_code(row["secret"], step, now, back)):
                return row
    return None


def make_token(sess, ip, now=None):
    """Proof that this device typed a valid class code. Tied to the session and the device's IP."""
    issued = int(time.time() if now is None else now)
    return f"{sess['id']}.{issued}.{_sign(sess['secret'], f'tok:{sess['id']}:{issued}:{ip}')[:32]}"


def session_from_token(db, token, ip, max_age, now=None):
    """The open session this token belongs to, or None if it is forged, expired or from another IP."""
    now = int(time.time() if now is None else now)
    try:
        sid_text, issued_text, sig = str(token).split(".")
        sid, issued = int(sid_text), int(issued_text)
    except ValueError:
        return None
    if not 0 <= now - issued <= max_age:
        return None
    sess = db.execute(
        "SELECT * FROM sessions WHERE id = ? AND status = 'open' AND expires_at > ?", (sid, now)
    ).fetchone()
    if sess is None:
        return None
    expected = _sign(sess["secret"], f"tok:{sid}:{issued}:{ip}")[:32]
    return sess if hmac.compare_digest(sig, expected) else None


def make_challenge(sess, ip, seconds, now=None):
    """The server picks 'left' or 'right' at random. Returns (direction, signed challenge)."""
    direction = secrets.choice(["left", "right"])
    expiry = int(time.time() if now is None else now) + seconds
    sig = _sign(sess["secret"], f"chal:{sess['id']}:{direction}:{expiry}:{ip}")[:32]
    return direction, f"{direction}.{expiry}.{sig}"


def read_challenge(sess, challenge, ip, now=None):
    """'left' / 'right' if the challenge is genuine and not expired, otherwise None."""
    now = int(time.time() if now is None else now)
    try:
        direction, expiry_text, sig = str(challenge).split(".")
        expiry = int(expiry_text)
    except ValueError:
        return None
    if direction not in ("left", "right") or now > expiry:
        return None
    expected = _sign(sess["secret"], f"chal:{sess['id']}:{direction}:{expiry}:{ip}")[:32]
    return direction if hmac.compare_digest(sig, expected) else None


def ip_allowed(ip, networks):
    """True when no network restriction is set, or `ip` is inside one of the allowed networks."""
    if not networks:
        return True
    try:
        address = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(address in ipaddress.ip_network(net, strict=False) for net in networks)


def image_from_data_url(data_url):
    """'data:image/jpeg;base64,....' (sent by the browser) -> OpenCV image, or None."""
    if not data_url or not isinstance(data_url, str):
        return None
    try:
        raw = base64.b64decode(data_url.split(",", 1)[-1])
    except ValueError:
        return None
    return decode_image(raw)


def make_id_card_png(roll_no, name):
    """Create an ID card image (QR code with the roll number + text) as PNG bytes."""
    encoder = cv2.QRCodeEncoder.create()
    qr = encoder.encode(roll_no)
    qr = cv2.resize(qr, (320, 320), interpolation=cv2.INTER_NEAREST)
    # white border (quiet zone) so the scanner can find the QR easily
    qr = cv2.copyMakeBorder(qr, 40, 100, 40, 40, cv2.BORDER_CONSTANT, value=255)
    # OpenCV's putText supports plain English letters only
    safe_name = name.encode("ascii", "ignore").decode() or roll_no
    cv2.putText(qr, safe_name[:26], (40, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    cv2.putText(qr, roll_no, (40, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    ok, buffer = cv2.imencode(".png", qr)
    return buffer.tobytes()


# ------------------------------------------------------------- app factory

def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_object(config)
    if test_config:
        app.config.update(test_config)

    app.teardown_appcontext(close_db)
    app.jinja_env.filters["fmt_time"] = fmt_time
    with app.app_context():
        init_db()

    # The face engine loads its models only when first used
    app.extensions["face_engine"] = FaceEngine(
        app.config["MODEL_DIR"], app.config["MIN_FACE_WIDTH"]
    )

    @app.before_request
    def auto_close_sessions():
        close_expired_sessions(get_db())

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if "teacher_id" not in session:
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        return wrapped

    # ------------------------------------------------------------ login

    @app.route("/")
    def index():
        return redirect(url_for("dashboard" if "teacher_id" in session else "login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            teacher = get_db().execute(
                "SELECT * FROM teachers WHERE username = ?", (username,)
            ).fetchone()
            if teacher and check_password_hash(teacher["password_hash"], password):
                session.clear()
                session["teacher_id"] = teacher["id"]
                session["username"] = teacher["username"]
                return redirect(url_for("dashboard"))
            flash("Wrong username or password.", "error")
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    # -------------------------------------------------------- dashboard

    @app.route("/dashboard")
    @login_required
    def dashboard():
        db = get_db()
        teacher_id = session["teacher_id"]
        active = db.execute(
            "SELECT * FROM sessions WHERE teacher_id = ? AND status = 'open'",
            (teacher_id,),
        ).fetchone()
        remaining = max(0, active["expires_at"] - int(time.time())) if active else 0
        present_now = 0
        if active:
            present_now = db.execute(
                "SELECT COUNT(*) FROM attendance WHERE session_id = ?", (active["id"],)
            ).fetchone()[0]
        past = db.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM attendance a WHERE a.session_id = s.id) AS present "
            "FROM sessions s WHERE s.teacher_id = ? AND s.status = 'closed' "
            "ORDER BY s.started_at DESC LIMIT 15",
            (teacher_id,),
        ).fetchall()
        total_students = db.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        return render_template(
            "dashboard.html", active=active, remaining=remaining,
            present_now=present_now, past=past, total_students=total_students,
            minutes=app.config["SESSION_MINUTES"],
            code=join_code(active["secret"], app.config["CODE_STEP_SECONDS"]) if active else None,
            code_left=code_seconds_left(app.config["CODE_STEP_SECONDS"]),
            checkin_url=url_for("checkin_page", _external=True),
        )

    @app.route("/session/<int:session_id>/live")
    @login_required
    def session_live(session_id):
        """Small JSON feed the dashboard polls every few seconds."""
        db = get_db()
        sess = db.execute(
            "SELECT * FROM sessions WHERE id = ? AND teacher_id = ?",
            (session_id, session["teacher_id"]),
        ).fetchone()
        if sess is None:
            abort(404)
        present = db.execute(
            "SELECT COUNT(*) FROM attendance WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
        total = db.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        recent = db.execute(
            "SELECT st.roll_no, st.name, a.marked_at FROM attendance a "
            "JOIN students st ON st.id = a.student_id "
            "WHERE a.session_id = ? ORDER BY a.marked_at DESC LIMIT 8",
            (session_id,),
        ).fetchall()
        rejected = db.execute(
            "SELECT roll_no, reason, detail, at FROM attempts WHERE session_id = ? "
            "ORDER BY at DESC, id DESC LIMIT 8",
            (session_id,),
        ).fetchall()
        is_open = sess["status"] == "open"
        step = app.config["CODE_STEP_SECONDS"]
        return jsonify(
            status=sess["status"],
            remaining=max(0, sess["expires_at"] - int(time.time())) if is_open else 0,
            code=join_code(sess["secret"], step) if is_open else None,
            code_left=code_seconds_left(step) if is_open else 0,
            present=present,
            total=total,
            recent=[{"roll_no": r["roll_no"], "name": r["name"], "time": fmt_time(r["marked_at"])}
                    for r in recent],
            rejected=[{"roll_no": r["roll_no"] or "unknown card",
                       "reason": REASON_LABELS.get(r["reason"], r["reason"]),
                       "time": fmt_time(r["at"])} for r in rejected],
        )

    # --------------------------------------------------------- sessions

    @app.route("/session/start", methods=["POST"])
    @login_required
    def start_session():
        db = get_db()
        teacher_id = session["teacher_id"]
        subject = request.form.get("subject", "").strip()
        class_name = request.form.get("class_name", "").strip()
        if not subject:
            flash("Please enter the subject.", "error")
            return redirect(url_for("dashboard"))
        already = db.execute(
            "SELECT 1 FROM sessions WHERE teacher_id = ? AND status = 'open'", (teacher_id,)
        ).fetchone()
        if already:
            flash("A session is already open. Close it before starting a new one.", "error")
            return redirect(url_for("dashboard"))
        now = int(time.time())
        db.execute(
            "INSERT INTO sessions (teacher_id, subject, class_name, started_at, expires_at, status, secret) "
            "VALUES (?, ?, ?, ?, ?, 'open', ?)",
            (teacher_id, subject, class_name, now,
             now + app.config["SESSION_MINUTES"] * 60, secrets.token_hex(16)),
        )
        db.commit()
        flash(f"Attendance started. It closes automatically in {app.config['SESSION_MINUTES']} minutes.", "ok")
        return redirect(url_for("dashboard"))

    @app.route("/session/<int:session_id>/close", methods=["POST"])
    @login_required
    def close_session(session_id):
        db = get_db()
        db.execute(
            "UPDATE sessions SET status = 'closed', closed_at = ? "
            "WHERE id = ? AND teacher_id = ? AND status = 'open'",
            (int(time.time()), session_id, session["teacher_id"]),
        )
        db.commit()
        flash("Attendance closed. You can download the report below.", "ok")
        return redirect(url_for("dashboard"))

    @app.route("/session/<int:session_id>/report.xlsx")
    @login_required
    def report(session_id):
        db = get_db()
        sess = db.execute(
            "SELECT * FROM sessions WHERE id = ? AND teacher_id = ?",
            (session_id, session["teacher_id"]),
        ).fetchone()
        if sess is None:
            abort(404)
        rows = db.execute(
            "SELECT st.roll_no, st.name, st.department, a.marked_at "
            "FROM students st LEFT JOIN attendance a "
            "ON a.student_id = st.id AND a.session_id = ? "
            "ORDER BY st.roll_no",
            (session_id,),
        ).fetchall()

        wb = Workbook()
        ws = wb.active
        ws.title = "Attendance"
        ws.append(["Subject", sess["subject"]])
        ws.append(["Class", sess["class_name"] or "-"])
        ws.append(["Started", fmt_time(sess["started_at"])])
        ws.append([])
        ws.append(["Roll No", "Name", "Department", "Status", "Time marked"])
        for cell in ws[5]:
            cell.font = Font(bold=True)
        present = 0
        for r in rows:
            is_present = r["marked_at"] is not None
            present += is_present
            ws.append([r["roll_no"], r["name"], r["department"] or "-",
                       "Present" if is_present else "Absent",
                       fmt_time(r["marked_at"]) if is_present else "-"])
        ws.append([])
        ws.append(["Total students", len(rows)])
        ws.append(["Present", present])
        ws.append(["Absent", len(rows) - present])
        for col, width in zip("ABCDE", (14, 28, 16, 12, 26)):
            ws.column_dimensions[col].width = width

        # second sheet: every check-in that was rejected (useful to spot proxy attempts)
        rejected = db.execute(
            "SELECT at, roll_no, reason, detail FROM attempts WHERE session_id = ? ORDER BY at",
            (session_id,),
        ).fetchall()
        ws2 = wb.create_sheet("Rejected attempts")
        ws2.append(["Time", "ID card (roll no)", "Reason", "Details"])
        for cell in ws2[1]:
            cell.font = Font(bold=True)
        for r in rejected:
            ws2.append([fmt_time(r["at"]), r["roll_no"] or "-",
                        REASON_LABELS.get(r["reason"], r["reason"]), r["detail"] or ""])
        for col, width in zip("ABCD", (26, 18, 44, 40)):
            ws2.column_dimensions[col].width = width

        out = io.BytesIO()
        wb.save(out)
        out.seek(0)
        filename = f"attendance_{sess['subject'].replace(' ', '_')}_{sess['id']}.xlsx"
        return send_file(
            out, as_attachment=True, download_name=filename,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    # --------------------------------------------------------- students

    @app.route("/students")
    @login_required
    def students():
        rows = get_db().execute(
            "SELECT roll_no, name, department, face_data IS NOT NULL AS has_face "
            "FROM students ORDER BY roll_no"
        ).fetchall()
        return render_template("students.html", students=rows)

    @app.route("/students/register", methods=["GET", "POST"])
    @login_required
    def register_student():
        if request.method == "POST":
            roll_no = request.form.get("roll_no", "").strip().upper()
            name = request.form.get("name", "").strip()
            department = request.form.get("department", "").strip()
            if not roll_no or not name:
                flash("Roll number and name are required.", "error")
                return render_template("register_student.html")
            try:
                db = get_db()
                db.execute(
                    "INSERT INTO students (roll_no, name, department) VALUES (?, ?, ?)",
                    (roll_no, name, department),
                )
                db.commit()
            except sqlite3.IntegrityError:
                flash(f"Roll number {roll_no} is already registered.", "error")
                return render_template("register_student.html")
            flash(f"{name} registered. Now capture the face.", "ok")
            return redirect(url_for("register_face", roll_no=roll_no))
        return render_template("register_student.html")

    @app.route("/students/<roll_no>/face", methods=["GET", "POST"])
    @login_required
    def register_face(roll_no):
        db = get_db()
        student = db.execute(
            "SELECT id, roll_no, name, face_data FROM students WHERE roll_no = ?",
            (roll_no.upper(),),
        ).fetchone()
        if student is None:
            abort(404)
        engine = app.extensions["face_engine"]

        if request.method == "GET":
            return render_template(
                "register_face.html", student=student,
                models_ready=engine.models_present(),
            )

        # ---- POST: the browser sends several webcam photos as JSON ----
        if not engine.models_present():
            return jsonify(ok=False, message="Face models are missing. Run: python download_models.py"), 503
        images = (request.get_json(silent=True) or {}).get("images", [])
        if not images or len(images) > 12:
            return jsonify(ok=False, message="No photos were received."), 400

        good, problems = [], []
        try:
            for data_url in images:
                try:
                    raw = base64.b64decode(str(data_url).split(",", 1)[-1])
                except ValueError:
                    problems.append("bad_image")
                    continue
                result = engine.extract(decode_image(raw))
                if result.status == "ok":
                    good.append(result.embedding)
                else:
                    problems.append(result.status)
        except Exception as exc:  # e.g. a damaged model file
            return jsonify(ok=False, message=f"Face engine error: {exc}"), 500

        needed = app.config["MIN_FACE_SAMPLES"]
        if len(good) < needed:
            main_problem = max(set(problems), key=problems.count) if problems else "no_face"
            return jsonify(
                ok=False,
                message=f"Only {len(good)} usable photo(s), need {needed}. {STATUS_MESSAGES[main_problem]}",
            ), 422

        # all photos must be of the same person: drop any that differ from the average
        centroid = normalize(np.mean(good, axis=0))
        kept = [e for e in good if similarity(e, centroid) >= app.config["FACE_SAMPLE_CONSISTENCY"]]
        if len(kept) < needed:
            return jsonify(
                ok=False,
                message="The photos do not look like the same person. Retake with only the student in front of the camera.",
            ), 422
        final = normalize(np.mean(kept, axis=0))

        # the same face must not be registered under two different roll numbers
        others = db.execute(
            "SELECT roll_no, name, face_data FROM students WHERE id != ? AND face_data IS NOT NULL",
            (student["id"],),
        ).fetchall()
        for other in others:
            if similarity(final, embedding_from_bytes(other["face_data"])) >= app.config["FACE_MATCH_THRESHOLD"]:
                return jsonify(
                    ok=False,
                    message=f"This face is already registered for {other['name']} ({other['roll_no']}).",
                ), 409

        db.execute("UPDATE students SET face_data = ? WHERE id = ?",
                   (embedding_to_bytes(final), student["id"]))
        db.commit()
        return jsonify(
            ok=True,
            message=f"Face saved for {student['name']} using {len(kept)} photos.",
            redirect=url_for("students"),
        )

    @app.route("/students/<roll_no>/delete", methods=["POST"])
    @login_required
    def delete_student(roll_no):
        db = get_db()
        student = db.execute(
            "SELECT id, name FROM students WHERE roll_no = ?", (roll_no.upper(),)
        ).fetchone()
        if student is None:
            abort(404)
        db.execute("DELETE FROM attendance WHERE student_id = ?", (student["id"],))
        db.execute("DELETE FROM students WHERE id = ?", (student["id"],))
        db.commit()
        flash(f"{student['name']} ({roll_no.upper()}) was deleted.", "ok")
        return redirect(url_for("students"))

    @app.route("/students/<roll_no>/card.png")
    @login_required
    def id_card(roll_no):
        student = get_db().execute(
            "SELECT roll_no, name FROM students WHERE roll_no = ?", (roll_no.upper(),)
        ).fetchone()
        if student is None:
            abort(404)
        png = make_id_card_png(student["roll_no"], student["name"])
        return send_file(
            io.BytesIO(png), mimetype="image/png", as_attachment=True,
            download_name=f"idcard_{student['roll_no']}.png",
        )

    # ----------------------------------------------- student check-in (no login)
    #
    # Flow:  /join (class code) -> token
    #        /scan  (ID card QR, repeated until read)
    #        /challenge (server picks "turn left" or "turn right")
    #        /mark  (ID card picture + camera pictures + token + challenge) -> attendance

    def client_ip():
        return request.remote_addr or ""

    def log_attempt(db, session_id, roll_no, reason, detail=""):
        db.execute(
            "INSERT INTO attempts (session_id, roll_no, ip, reason, detail, at) VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, roll_no, client_ip(), reason, detail, int(time.time())),
        )
        db.commit()

    def failed_attempts(db, session_id):
        marks = ",".join("?" * len(LOCKOUT_REASONS))
        return db.execute(
            f"SELECT COUNT(*) FROM attempts WHERE session_id = ? AND ip = ? AND reason IN ({marks})",
            (session_id, client_ip(), *LOCKOUT_REASONS),
        ).fetchone()[0]

    def checked_session(db, data):
        """Network check + token check shared by scan / challenge / mark.
        Returns (session, None) or (None, (json_response, status))."""
        if not ip_allowed(client_ip(), app.config["ALLOWED_NETWORKS"]):
            return None, (jsonify(ok=False, found=False,
                                  message="Connect to the college Wi-Fi to mark attendance."), 403)
        sess = session_from_token(db, data.get("token"), client_ip(), app.config["CHECKIN_TOKEN_SECONDS"])
        if sess is None:
            return None, (jsonify(ok=False, found=False, expired=True,
                                  message="Attendance has closed or your check-in link expired. "
                                          "Enter the class code again."), 404)
        return sess, None

    @app.route("/checkin")
    def checkin_page():
        return render_template("checkin.html")

    @app.route("/checkin/join", methods=["POST"])
    def checkin_join():
        """Step 1: the student types the class code that is on the teacher's screen right now."""
        if not ip_allowed(client_ip(), app.config["ALLOWED_NETWORKS"]):
            return jsonify(ok=False, message="Connect to the college Wi-Fi to mark attendance."), 403
        data = request.get_json(silent=True) or {}
        sess = find_session_by_code(get_db(), str(data.get("code", "")), app.config["CODE_STEP_SECONDS"])
        if sess is None:
            return jsonify(ok=False, message="That class code is wrong or has changed, or attendance "
                                             "has closed. Type the code that is on the screen now."), 404
        return jsonify(
            ok=True, subject=sess["subject"], class_name=sess["class_name"] or "",
            seconds_left=max(0, sess["expires_at"] - int(time.time())),
            token=make_token(sess, client_ip()),
        )

    @app.route("/checkin/scan", methods=["POST"])
    def checkin_scan():
        """Step 2: the browser keeps sending camera pictures until the ID card QR is read."""
        db = get_db()
        data = request.get_json(silent=True) or {}
        sess, error = checked_session(db, data)
        if error:
            return error
        img = image_from_data_url(data.get("image"))
        if img is None:
            return jsonify(ok=False, found=False, message="The picture could not be read."), 400
        text = decode_qr(img)
        if not text:
            return jsonify(ok=False, found=False)          # no QR in this picture yet - keep trying
        student = db.execute(
            "SELECT roll_no, name FROM students WHERE roll_no = ?", (text.upper(),)
        ).fetchone()
        if student is None:
            return jsonify(ok=False, found=True, message="This ID card is not registered in the system.")
        return jsonify(ok=True, found=True, roll_no=student["roll_no"], name=student["name"])

    @app.route("/checkin/challenge", methods=["POST"])
    def checkin_challenge():
        """Step 3: the server randomly asks the student to turn their head left or right."""
        data = request.get_json(silent=True) or {}
        sess, error = checked_session(get_db(), data)
        if error:
            return error
        direction, challenge = make_challenge(sess, client_ip(), app.config["CHALLENGE_SECONDS"])
        return jsonify(ok=True, direction=direction, challenge=challenge)

    @app.route("/checkin/mark", methods=["POST"])
    def checkin_mark():
        """Step 4: ID card + face + head turn -> verify everything -> mark present."""
        db = get_db()
        cfg = app.config
        data = request.get_json(silent=True) or {}
        sess, error = checked_session(db, data)
        if error:
            return error
        engine = app.extensions["face_engine"]
        if not engine.models_present():
            return jsonify(ok=False, message="Face models are missing on the server."), 503

        # 0) too many failed attempts from this device in this session?
        if failed_attempts(db, sess["id"]) >= cfg["MAX_FAILED_ATTEMPTS"]:
            return jsonify(ok=False, locked=True,
                           message="Too many failed attempts from this device. Please meet your teacher."), 423

        direction = read_challenge(sess, data.get("challenge"), client_ip())
        if direction is None:
            return jsonify(ok=False, retry=True,
                           message="The head-turn request expired. Press Try again."), 422

        # 1) who does the ID card say this is? (read again here: never trust the browser)
        id_img = image_from_data_url(data.get("id_image"))
        roll_no = decode_qr(id_img) if id_img is not None else ""
        if not roll_no:
            return jsonify(ok=False, message="The ID card could not be read. Hold the QR code steady and try again."), 422
        student = db.execute(
            "SELECT id, roll_no, name, face_data FROM students WHERE roll_no = ?", (roll_no.upper(),)
        ).fetchone()
        if student is None:
            return jsonify(ok=False, message="This ID card is not registered in the system."), 404
        if student["face_data"] is None:
            return jsonify(ok=False, message="Your face is not registered yet. Please meet your teacher."), 409

        # 2) read every camera picture (in the order they were taken)
        frames = data.get("face_images") or []
        if not isinstance(frames, list) or not 3 <= len(frames) <= 12:
            return jsonify(ok=False, message="The face pictures were not received. Try again."), 400
        results, problems = [], []
        try:
            for item in frames:
                result = engine.extract(image_from_data_url(item))
                results.append(result)
                if result.status != "ok":
                    problems.append(result.status)
        except Exception as exc:
            return jsonify(ok=False, message=f"Face engine error: {exc}"), 500

        usable = [(i, r) for i, r in enumerate(results) if r.status == "ok" and r.yaw is not None]
        straight = [(i, r) for i, r in usable if abs(r.yaw) <= cfg["FRONTAL_MAX_YAW"]]
        if len(straight) < 2:
            if not usable:
                main_problem = max(set(problems), key=problems.count) if problems else "no_face"
                message = STATUS_MESSAGES[main_problem]
            else:
                message = "Look straight at the camera when asked, then turn your head only after the instruction."
            log_attempt(db, sess["id"], student["roll_no"], "no_clear_face", message)
            return jsonify(ok=False, message=message), 422

        # 3) does the straight-on face match the face saved for THIS ID card?
        straight_face = normalize(np.mean([r.embedding for _, r in straight], axis=0))
        score = similarity(straight_face, embedding_from_bytes(student["face_data"]))
        if score < cfg["FACE_MATCH_THRESHOLD"]:
            log_attempt(db, sess["id"], student["roll_no"], "face_mismatch", f"match score {score:.2f}")
            return jsonify(ok=False, score=round(score, 2),
                           message="Your face does not match this ID card. Attendance not marked."), 403

        # 4) liveness: did the person really turn their head the way the server asked?
        sign = 1 if direction == "left" else -1                    # left = positive yaw
        turned = [(i, r) for i, r in usable if r.yaw * sign >= cfg["TURN_MIN_YAW"]]
        wrong_way = [r for _, r in usable if r.yaw * sign <= -cfg["TURN_MIN_YAW"]]
        yaws = [r.yaw for _, r in usable]
        yaw_range = {"yaw_min": round(min(yaws), 2), "yaw_max": round(max(yaws), 2)}
        problem = None
        if not turned:
            problem = (f"You turned the other way. Turn your head to your {direction.upper()}."
                       if wrong_way else
                       f"Turn your head clearly to your {direction.upper()}, then come back.")
        elif turned[0][0] < straight[0][0]:
            problem = "Look straight first, then turn your head when asked."
        else:
            turned_face = normalize(np.mean([r.embedding for _, r in turned], axis=0))
            if similarity(turned_face, straight_face) < cfg["SAME_PERSON_MIN"]:
                problem = "The face changed during the check. Only the student should be in front of the camera."
        if problem:
            log_attempt(db, sess["id"], student["roll_no"], "liveness_failed",
                        f"asked: {direction}; measured head turn {yaw_range['yaw_min']} to {yaw_range['yaw_max']}")
            return jsonify(ok=False, message=problem, **yaw_range), 403

        # 5) mark present (once per session)
        try:
            db.execute(
                "INSERT INTO attendance (session_id, student_id, marked_at) VALUES (?, ?, ?)",
                (sess["id"], student["id"], int(time.time())),
            )
            db.commit()
        except sqlite3.IntegrityError:
            return jsonify(
                ok=True, already=True, score=round(score, 2),
                message=f"{student['name']}, your attendance was already marked.",
            )
        return jsonify(
            ok=True, already=False, score=round(score, 2),
            message=f"Attendance marked for {student['name']} ({student['roll_no']}).",
        )

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
