"""
run.py — Development convenience runner.
BUG-4 fix: imports from main.py, not the non-existent app package.
"""
import os
import sys

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import app

if __name__ == '__main__':
    host  = os.environ.get('FLASK_HOST', 'localhost')
    port  = int(os.environ.get('FLASK_PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    app.logger.info('Starting dev server on %s:%s', host, port)
    app.run(debug=debug, host=host, port=port, threaded=True)
