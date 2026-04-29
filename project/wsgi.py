"""
wsgi.py — Production entry point.

BUG-4/5 fix: Original imported `from app import create_app` which referenced
a non-existent `app/` package. Now imports the `app` Flask object from main.py.

Run with:
    python wsgi.py           # development
    gunicorn wsgi:app        # production (Gunicorn)
    waitress-serve --host=0.0.0.0 --port=5000 wsgi:app  # production (Windows)
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Add project root to path so `import main` works from any cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import app  # noqa: E402  (import after sys.path setup)

if __name__ == '__main__':
    host  = os.environ.get('FLASK_HOST', 'localhost')
    port  = int(os.environ.get('FLASK_PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'

    print('\n╔═══════════════════════════════════════════════════════════╗')
    print('║   Face Recognition Attendance System (Production-Grade)   ║')
    print('║   Version 2.1 — Bug-Fixed                                ║')
    print('╚═══════════════════════════════════════════════════════════╝\n')
    print(f'🚀 Starting server on http://{host}:{port}')
    print(f'📊 Dashboard:    http://{host}:{port}/')
    print(f'👥 Users:        http://{host}:{port}/users')
    print(f'📋 Attendance:   http://{host}:{port}/attendance\n')

    app.run(debug=debug, host=host, port=port, threaded=True)
