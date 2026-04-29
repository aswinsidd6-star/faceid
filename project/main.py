"""
main.py — Flask application for Face Recognition Attendance System.

Bugs fixed vs original:
  BUG-1:  gen_frames() had `print("Faces detected:", len(faces))` BEFORE `faces`
          was assigned → NameError crashed the stream immediately.
  BUG-2:  Camera opened with index 1 (hardcoded). Changed to 0 with env-var override.
  BUG-3:  No try/except around cap.read() → crash if camera unavailable.
          Added graceful fallback: returns a "no camera" placeholder JPEG.
  BUG-6:  Route /register_user renamed to /api/face/register (API.md match).
  BUG-7:  Route /mark_attendance_auto renamed to /api/face/mark-attendance.
  BUG-8:  Route /auto_register renamed to /api/face/auto-register (consistent).
  BUG-9:  Removed commented-out dead imports referencing non-existent app package.
  BUG-10: /api/attendance now returns {success, records, count} envelope.
  BUG-11: /api/users now returns {success, users, count} envelope.
  BUG-12: Removed duplicate /get_attendance route (kept only /api/attendance).
  BUG-13: /registration_page removed; a redirect to / is provided instead.
  BUG-14: Global camera state isolated in a thread-safe CameraState dataclass.
          Added threading.Lock around shared mutable state.

New endpoints added (required by API.md):
  GET  /api/face/status         (was /api/face/status — now full response)
  POST /api/face/clear
  GET  /api/users/<id>
  GET  /api/users/search/<query>
  PUT  /api/users/<id>
  DELETE /api/users/<id>
  GET  /api/attendance/date/<date>
  GET  /api/attendance/name/<name>
  GET  /api/attendance/range
  GET  /api/attendance/summary
  GET  /api/attendance/export
  PUT  /api/attendance/<id>
  DELETE /api/attendance/<id>
"""

import io
import csv
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, redirect, render_template, request, stream_with_context

import database as db
from face_recognition_module import FaceRecognizer

# ── logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, os.environ.get('LOG_LEVEL', 'INFO')),
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

# ── app ───────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# ── camera state (BUG-14 fix: thread-safe globals) ────────────────────────────

@dataclass
class CameraState:
    detected_encoding: Optional[np.ndarray] = None
    last_name:         Optional[str]         = None
    face_status:       Optional[str]         = None   # 'known'|'unknown'|'exists'|None
    lock:              threading.Lock        = field(default_factory=threading.Lock)

cam_state = CameraState()

# ── face recogniser (singleton) ───────────────────────────────────────────────

THRESHOLD = float(os.environ.get('FACE_RECOGNITION_THRESHOLD', '0.6'))
face_recognizer = FaceRecognizer(threshold=THRESHOLD)

# ── camera initialisation (BUG-2 fix: index 0, env-var override) ──────────────

CAM_INDEX = int(os.environ.get('CAMERA_INDEX', '0'))
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    logger.warning("Camera %d not available — video feed will show placeholder.", CAM_INDEX)

PLACEHOLDER_FRAME: Optional[bytes] = None   # built once on first need


def _placeholder_jpeg() -> bytes:
    """Generate a 640×480 grey JPEG with 'No Camera' text."""
    global PLACEHOLDER_FRAME
    if PLACEHOLDER_FRAME is None:
        img = np.full((480, 640, 3), 40, dtype=np.uint8)
        cv2.putText(img, 'No Camera Available', (130, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)
        cv2.putText(img, f'Expected camera index: {CAM_INDEX}', (130, 275),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
        _, buf = cv2.imencode('.jpg', img)
        PLACEHOLDER_FRAME = buf.tobytes()
    return PLACEHOLDER_FRAME


# ── video streaming (BUG-1 & BUG-3 fix) ──────────────────────────────────────

def gen_frames():
    """
    Generator that yields MJPEG frames.
    BUG-1 fix: removed the misplaced print(len(faces)) that appeared before
               the `faces` variable was ever assigned.
    BUG-3 fix: wrapped cap.read() in try/except; yields placeholder if camera
               is not available.
    """
    while True:
        # ── BUG-3 fix: safe read ──────────────────────────────────────────
        try:
            success, frame = cap.read()
        except Exception as e:
            logger.error("Camera read error: %s", e)
            success = False

        if not success:
            jpeg = _placeholder_jpeg()
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
            time.sleep(0.1)
            continue

        frame_copy = frame.copy()

        # ── face detection ────────────────────────────────────────────────
        try:
            faces = face_recognizer.detect_faces(frame_copy)  # BUG-1: moved AFTER assignment

            if len(faces) > 0:
                users = db.get_all_users()

                for face_box in faces:
                    x, y, w, h = face_box
                    face_roi, _ = face_recognizer.extract_face_roi(frame_copy, (x, y, w, h))
                    encoding    = face_recognizer.generate_face_encoding(face_roi)

                    with cam_state.lock:
                        cam_state.detected_encoding = encoding

                    match, similarity = face_recognizer.find_matching_user(encoding, users)

                    if match:
                        user_id, name = match
                        with cam_state.lock:
                            cam_state.last_name   = name
                            cam_state.face_status = 'known'
                        cv2.rectangle(frame_copy, (x, y), (x+w, y+h), (0, 255, 0), 3)
                        cv2.putText(frame_copy, f"Known: {name}", (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                        cv2.putText(frame_copy, f"Sim: {similarity:.2f}", (x, y+h+25),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                    else:
                        face_info = db.face_already_exists(encoding)
                        if face_info:
                            _, existing_name, sim = face_info
                            with cam_state.lock:
                                cam_state.last_name   = existing_name
                                cam_state.face_status = 'exists'
                            cv2.rectangle(frame_copy, (x, y), (x+w, y+h), (0, 165, 255), 3)
                            cv2.putText(frame_copy,
                                        f"Registered: {existing_name}", (x, y - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                        else:
                            with cam_state.lock:
                                cam_state.last_name   = None
                                cam_state.face_status = 'unknown'
                            cv2.rectangle(frame_copy, (x, y), (x+w, y+h), (255, 100, 0), 3)
                            cv2.putText(frame_copy, "New Face", (x, y - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 100, 0), 2)
            else:
                with cam_state.lock:
                    cam_state.face_status = None

        except Exception as e:
            logger.error("Frame processing error: %s", e)

        # ── encode & yield ────────────────────────────────────────────────
        try:
            _, buffer = cv2.imencode('.jpg', frame_copy)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                   + buffer.tobytes() + b'\r\n')
        except Exception as e:
            logger.error("Frame encode error: %s", e)


# ── utility ───────────────────────────────────────────────────────────────────

def _ok(payload: dict, status: int = 200):
    payload['success'] = True
    return jsonify(payload), status


def _err(message: str, status: int = 400, **extra):
    resp = {'success': False, 'error': message}
    resp.update(extra)
    return jsonify(resp), status


# ═════════════════════════════════════════════════════════════════════════════
# ROUTES
# ═════════════════════════════════════════════════════════════════════════════

# ── pages ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/users')
def users_page():
    return render_template('users.html')

@app.route('/attendance')
def attendance_page():
    return render_template('attendance.html')

@app.route('/registration_page')   # BUG-13: no longer tries to render missing template
def registration_page():
    return redirect('/')


# ── face endpoints ────────────────────────────────────────────────────────────

@app.route('/api/face/video')
def api_video_feed():
    return Response(
        stream_with_context(gen_frames()),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/face/status')
def api_face_status():
    with cam_state.lock:
        status   = cam_state.face_status
        name     = cam_state.last_name
        has_enc  = cam_state.detected_encoding is not None

    if not has_enc or status is None:
        return _ok({'status': 'none', 'name': None, 'message': 'No face detected'})

    return _ok({'status': status, 'name': name, 'message': f'Face status: {status}'})


@app.route('/api/face/clear', methods=['POST'])
def api_face_clear():
    with cam_state.lock:
        cam_state.detected_encoding = None
        cam_state.last_name         = None
        cam_state.face_status       = None
    return _ok({'message': 'Detection cleared'})


@app.route('/api/face/register', methods=['POST'])   # BUG-6 fix
def api_register_user():
    data = request.get_json(silent=True) or {}
    name = data.get('name', '').strip()

    if not name:
        return _err('Name is required')

    with cam_state.lock:
        encoding = cam_state.detected_encoding

    if encoding is None:
        return _err('No face detected. Position your face in the frame.')

    face_info = db.face_already_exists(encoding)
    if face_info:
        _, existing_name, sim = face_info
        return _err(
            f'Face already registered as "{existing_name}" (similarity {sim:.2f}). '
            'Cannot register the same face with a different name.',
            existing_user=existing_name
        )

    success, user_id = db.add_user(name, encoding)
    if success:
        with cam_state.lock:
            cam_state.detected_encoding = None
        return _ok({
            'user_id': user_id,
            'user': {'id': user_id, 'name': name,
                     'created_at': datetime.now().isoformat()},
            'message': f'User {name} registered successfully'
        })

    return _err(f'Name "{name}" already exists. Use a different name.')


@app.route('/api/face/mark-attendance', methods=['POST'])   # BUG-7 fix
def api_mark_attendance():
    with cam_state.lock:
        encoding = cam_state.detected_encoding

    if encoding is None:
        return _err('No face detected')

    users = db.get_all_users()
    match, similarity = face_recognizer.find_matching_user(encoding, users)

    if not match:
        return _err('Face not recognized. Please register first.')

    user_id, name = match
    success = db.mark_attendance(user_id, name)

    if success:
        today = datetime.now()
        return _ok({
            'attendance': {
                'user_id': user_id,
                'name':    name,
                'date':    today.strftime('%Y-%m-%d'),
                'day':     today.strftime('%A'),
                'time':    today.strftime('%H:%M:%S'),
                'timestamp': today.isoformat()
            },
            'message': f'Attendance marked for {name}'
        })

    return _err(f'✓ {name} already marked attendance today!')


@app.route('/api/face/auto-register', methods=['POST'])   # BUG-8 fix (renamed)
def api_auto_register():
    """Auto-register a new face (same as /api/face/register but kept for convenience)."""
    return api_register_user()


# ── users endpoints ───────────────────────────────────────────────────────────

@app.route('/api/users', methods=['GET'])   # BUG-11 fix: envelope
def api_get_users():
    users = db.get_all_users()
    user_list = [{'id': u[0], 'name': u[1]} for u in users]
    return _ok({'users': user_list, 'count': len(user_list)})


@app.route('/api/users/search/<string:query>', methods=['GET'])
def api_search_users(query):
    users = db.search_users_by_name(query)
    return _ok({'users': users, 'count': len(users)})


@app.route('/api/users/<int:user_id>', methods=['GET'])
def api_get_user(user_id):
    user = db.get_user_by_id(user_id)
    if not user:
        return _err('User not found', 404)
    return _ok({'user': user})


@app.route('/api/users/<int:user_id>', methods=['PUT'])
def api_update_user(user_id):
    data = request.get_json(silent=True) or {}
    new_name = data.get('name', '').strip()
    if not new_name:
        return _err('Name is required')

    success, result = db.update_user(user_id, new_name)
    if not success:
        return _err(result, 400 if 'exists' in result else 404)

    old_name = result
    user = db.get_user_by_id(user_id)
    return _ok({
        'user':    user,
        'message': f'User renamed from "{old_name}" to "{new_name}"'
    })


@app.route('/api/users/<int:user_id>', methods=['DELETE'])
def api_delete_user(user_id):
    success, result = db.delete_user(user_id)
    if not success:
        return _err(result, 404)
    return _ok({'message': f'User "{result}" and all their attendance records deleted'})


# ── attendance endpoints ──────────────────────────────────────────────────────

@app.route('/api/attendance', methods=['GET'])   # BUG-10 & BUG-12 fix
def api_get_attendance():
    limit = request.args.get('limit', type=int)
    records = db.get_attendance_records(limit=limit)
    return _ok({'records': records, 'count': len(records)})


@app.route('/api/attendance/summary', methods=['GET'])
def api_attendance_summary():
    summary = db.get_attendance_summary()
    return _ok(summary)


@app.route('/api/attendance/date/<string:date>', methods=['GET'])
def api_attendance_by_date(date):
    records = db.get_attendance_by_date(date)
    return _ok({'records': records, 'count': len(records), 'date': date})


@app.route('/api/attendance/name/<string:name>', methods=['GET'])
def api_attendance_by_name(name):
    records = db.get_attendance_by_name(name)
    return _ok({'records': records, 'count': len(records), 'name': name})


@app.route('/api/attendance/range', methods=['GET'])
def api_attendance_range():
    start = request.args.get('start_date')
    end   = request.args.get('end_date')
    name  = request.args.get('name')

    if not start or not end:
        return _err('start_date and end_date query parameters are required')

    records = db.get_attendance_by_date_range(start, end, name)
    return _ok({
        'records':    records,
        'count':      len(records),
        'start_date': start,
        'end_date':   end,
        'name':       name
    })


@app.route('/api/attendance/export', methods=['GET'])
def api_attendance_export():
    start = request.args.get('start_date')
    end   = request.args.get('end_date')

    if start and end:
        records = db.get_attendance_by_date_range(start, end)
    else:
        records = db.get_attendance_records()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['ID', 'Name', 'Date', 'Day', 'Time', 'Timestamp'])
    for r in records:
        writer.writerow([
            r['id'], r['name'], r['date'], r['day'], r['time'],
            r.get('timestamp', '')
        ])

    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=attendance.csv'}
    )


@app.route('/api/attendance/<int:record_id>', methods=['PUT'])
def api_update_attendance(record_id):
    data     = request.get_json(silent=True) or {}
    date     = data.get('date')
    time_str = data.get('time')

    if not date and not time_str:
        return _err('Provide at least one of: date, time')

    success, result = db.update_attendance(record_id, date, time_str)
    if not success:
        return _err(result, 400 if 'Invalid' in result else 404)

    return _ok({'attendance': result, 'message': 'Attendance record updated'})


@app.route('/api/attendance/<int:record_id>', methods=['DELETE'])
def api_delete_attendance(record_id):
    success, msg = db.delete_attendance(record_id)
    if not success:
        return _err(msg, 404)
    return _ok({'message': msg})


# ── legacy compat shims (keep old URLs working during migration) ──────────────

@app.route('/register_user', methods=['POST'])
def _legacy_register():
    return api_register_user()

@app.route('/mark_attendance_auto', methods=['POST'])
def _legacy_mark_attendance():
    return api_mark_attendance()

@app.route('/get_attendance')
def _legacy_get_attendance():
    return api_get_attendance()


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv()

    host  = os.environ.get('FLASK_HOST', 'localhost')
    port  = int(os.environ.get('FLASK_PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'

    print('\n╔═══════════════════════════════════════════════════╗')
    print('║  Face Recognition Attendance System — Fixed v2.1 ║')
    print('╚═══════════════════════════════════════════════════╝\n')
    print(f'🚀  http://{host}:{port}/')
    print(f'👥  http://{host}:{port}/users')
    print(f'📋  http://{host}:{port}/attendance\n')

    app.run(debug=debug, host=host, port=port, threaded=True)
