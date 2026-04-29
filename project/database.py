"""
database.py — SQLite data layer for the Face Recognition Attendance System.

Fixes applied vs original:
  BUG-15: Removed circular import of FaceRecognizer inside face_already_exists().
           cosine_similarity is now inlined with pure numpy.
  NEW:     Added full CRUD operations required by API.md:
           update_user, delete_attendance, get_attendance_by_name,
           get_attendance_by_date_range, get_attendance_summary,
           get_attendance_by_id, update_attendance, search_users_by_name
  FIX:     All connections use row_factory for dict-style access.
  FIX:     updated_at column added to users table.
"""

import sqlite3
import json
import logging
import os
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)

DB_FILE = os.environ.get('DB_FILE', 'attendance.db')
FACE_THRESHOLD = float(os.environ.get('FACE_RECOGNITION_THRESHOLD', '0.6'))


# ── helpers ──────────────────────────────────────────────────────────────────

def _conn():
    c = sqlite3.connect(DB_FILE)
    c.row_factory = sqlite3.Row
    return c


def _cosine_sim(a, b) -> float:
    """Inline cosine similarity — keeps DB layer free of FaceRecognizer import."""
    if isinstance(a, str):
        a = np.array(json.loads(a), dtype=np.float64)
    if isinstance(b, str):
        b = np.array(json.loads(b), dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-6)
    b = b / (np.linalg.norm(b) + 1e-6)
    return float(np.dot(a, b))


# ── schema ────────────────────────────────────────────────────────────────────

def init_db():
    db = _conn()
    db.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            name          TEXT    NOT NULL UNIQUE,
            face_encoding TEXT    NOT NULL,
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS attendance (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER NOT NULL,
            name      TEXT    NOT NULL,
            date      TEXT    NOT NULL,
            day       TEXT    NOT NULL,
            time      TEXT    NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
    ''')
    db.commit()
    db.close()
    logger.info("DB ready: %s", DB_FILE)


# ── users ─────────────────────────────────────────────────────────────────────

def add_user(name: str, face_encoding) -> tuple:
    """Returns (True, user_id) or (False, None)."""
    enc = json.dumps(
        face_encoding.tolist() if hasattr(face_encoding, 'tolist') else list(face_encoding)
    )
    db = _conn()
    try:
        cur = db.execute('INSERT INTO users (name, face_encoding) VALUES (?, ?)', (name, enc))
        db.commit()
        uid = cur.lastrowid
        logger.info("Registered user '%s' id=%s", name, uid)
        return True, uid
    except sqlite3.IntegrityError:
        logger.warning("Duplicate name '%s'", name)
        return False, None
    finally:
        db.close()


def get_all_users() -> list:
    """List of (id, name, face_encoding) tuples — same shape as original."""
    db = _conn()
    rows = db.execute('SELECT id, name, face_encoding FROM users ORDER BY name').fetchall()
    db.close()
    return [(r['id'], r['name'], r['face_encoding']) for r in rows]


def get_user_by_id(user_id: int):
    db = _conn()
    row = db.execute(
        'SELECT id, name, created_at, updated_at FROM users WHERE id = ?', (user_id,)
    ).fetchone()
    db.close()
    return dict(row) if row else None


def search_users_by_name(query: str) -> list:
    db = _conn()
    rows = db.execute(
        'SELECT id, name, created_at, updated_at FROM users WHERE LOWER(name) LIKE ?',
        (f'%{query.lower()}%',)
    ).fetchall()
    db.close()
    return [dict(r) for r in rows]


def update_user(user_id: int, new_name: str) -> tuple:
    """Returns (True, old_name) or (False, error_message)."""
    db = _conn()
    row = db.execute('SELECT name FROM users WHERE id = ?', (user_id,)).fetchone()
    if not row:
        db.close()
        return False, 'User not found'
    old_name = row['name']
    try:
        db.execute(
            'UPDATE users SET name = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?',
            (new_name, user_id)
        )
        db.execute('UPDATE attendance SET name = ? WHERE user_id = ?', (new_name, user_id))
        db.commit()
        logger.info("Renamed user %s: '%s' -> '%s'", user_id, old_name, new_name)
        return True, old_name
    except sqlite3.IntegrityError:
        return False, f'Name "{new_name}" already exists'
    finally:
        db.close()


def delete_user(user_id: int) -> tuple:
    """Returns (True, name) or (False, error_message)."""
    db = _conn()
    row = db.execute('SELECT name FROM users WHERE id = ?', (user_id,)).fetchone()
    if not row:
        db.close()
        return False, 'User not found'
    name = row['name']
    db.execute('DELETE FROM attendance WHERE user_id = ?', (user_id,))
    db.execute('DELETE FROM users WHERE id = ?', (user_id,))
    db.commit()
    db.close()
    logger.info("Deleted user '%s' and their attendance", name)
    return True, name


def face_already_exists(face_encoding, threshold: float = None):
    """
    Returns (user_id, name, similarity) if face matches an existing user, else None.
    FIX BUG-15: Uses inline _cosine_sim instead of importing FaceRecognizer.
    """
    thr = threshold if threshold is not None else FACE_THRESHOLD
    db = _conn()
    users = db.execute('SELECT id, name, face_encoding FROM users').fetchall()
    db.close()

    best_sim = -1.0
    best = None
    for u in users:
        try:
            sim = _cosine_sim(face_encoding, u['face_encoding'])
            if sim > best_sim:
                best_sim = sim
                best = (u['id'], u['name'], sim)
        except Exception as e:
            logger.debug("Encoding compare failed for user %s: %s", u['id'], e)

    return best if (best and best_sim >= thr) else None


# ── attendance ────────────────────────────────────────────────────────────────

def mark_attendance(user_id: int, name: str) -> bool:
    """Returns False if already marked today."""
    db = _conn()
    now  = datetime.now()
    date = now.strftime('%Y-%m-%d')
    day  = now.strftime('%A')
    time = now.strftime('%H:%M:%S')

    if db.execute(
        'SELECT id FROM attendance WHERE user_id = ? AND date = ?', (user_id, date)
    ).fetchone():
        db.close()
        return False

    db.execute(
        'INSERT INTO attendance (user_id, name, date, day, time) VALUES (?, ?, ?, ?, ?)',
        (user_id, name, date, day, time)
    )
    db.commit()
    db.close()
    logger.info("Attendance: '%s' at %s %s", name, date, time)
    return True


def get_attendance_records(limit: int = None) -> list:
    db = _conn()
    sql = ('SELECT id, user_id, name, date, day, time, timestamp '
           'FROM attendance ORDER BY timestamp DESC')
    if limit:
        sql += f' LIMIT {int(limit)}'
    rows = [dict(r) for r in db.execute(sql).fetchall()]
    db.close()
    return rows


def get_attendance_by_id(record_id: int):
    db = _conn()
    row = db.execute(
        'SELECT id, user_id, name, date, day, time, timestamp FROM attendance WHERE id = ?',
        (record_id,)
    ).fetchone()
    db.close()
    return dict(row) if row else None


def get_attendance_by_date(date: str) -> list:
    db = _conn()
    rows = db.execute(
        'SELECT id, user_id, name, date, day, time, timestamp '
        'FROM attendance WHERE date = ? ORDER BY time',
        (date,)
    ).fetchall()
    db.close()
    return [dict(r) for r in rows]


def get_attendance_by_name(name: str) -> list:
    db = _conn()
    rows = db.execute(
        'SELECT id, user_id, name, date, day, time, timestamp '
        'FROM attendance WHERE name = ? ORDER BY date DESC, time DESC',
        (name,)
    ).fetchall()
    db.close()
    return [dict(r) for r in rows]


def get_attendance_by_date_range(start_date: str, end_date: str, name: str = None) -> list:
    db = _conn()
    if name:
        rows = db.execute(
            'SELECT id, user_id, name, date, day, time, timestamp FROM attendance '
            'WHERE date BETWEEN ? AND ? AND name = ? ORDER BY date DESC, time DESC',
            (start_date, end_date, name)
        ).fetchall()
    else:
        rows = db.execute(
            'SELECT id, user_id, name, date, day, time, timestamp FROM attendance '
            'WHERE date BETWEEN ? AND ? ORDER BY date DESC, time DESC',
            (start_date, end_date)
        ).fetchall()
    db.close()
    return [dict(r) for r in rows]


def update_attendance(record_id: int, date: str = None, time_str: str = None) -> tuple:
    """Returns (True, updated_dict) or (False, error_message)."""
    db = _conn()
    row = db.execute(
        'SELECT id, user_id, name, date, day, time FROM attendance WHERE id = ?',
        (record_id,)
    ).fetchone()
    if not row:
        db.close()
        return False, 'Record not found'

    new_date = date or row['date']
    new_time = time_str or row['time']
    try:
        new_day = datetime.strptime(new_date, '%Y-%m-%d').strftime('%A')
    except ValueError:
        db.close()
        return False, 'Invalid date format — use YYYY-MM-DD'

    db.execute(
        'UPDATE attendance SET date = ?, day = ?, time = ? WHERE id = ?',
        (new_date, new_day, new_time, record_id)
    )
    db.commit()
    updated = dict(db.execute(
        'SELECT id, user_id, name, date, day, time, timestamp FROM attendance WHERE id = ?',
        (record_id,)
    ).fetchone())
    db.close()
    return True, updated


def delete_attendance(record_id: int) -> tuple:
    """Returns (True, message) or (False, error)."""
    db = _conn()
    row = db.execute(
        'SELECT name, date FROM attendance WHERE id = ?', (record_id,)
    ).fetchone()
    if not row:
        db.close()
        return False, 'Record not found'
    name, date = row['name'], row['date']
    db.execute('DELETE FROM attendance WHERE id = ?', (record_id,))
    db.commit()
    db.close()
    return True, f'Attendance record for {name} on {date} deleted'


def get_attendance_summary() -> dict:
    db = _conn()
    today = datetime.now().strftime('%Y-%m-%d')
    total     = db.execute('SELECT COUNT(*) FROM attendance').fetchone()[0]
    unique    = db.execute('SELECT COUNT(DISTINCT user_id) FROM attendance').fetchone()[0]
    today_cnt = db.execute(
        'SELECT COUNT(*) FROM attendance WHERE date = ?', (today,)
    ).fetchone()[0]
    db.close()
    return {
        'total_records':      total,
        'total_unique_users': unique,
        'today_attendance':   today_cnt
    }


# ── auto-init ─────────────────────────────────────────────────────────────────
init_db()
