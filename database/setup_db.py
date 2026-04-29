import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.db import init_db


if __name__ == "__main__":
    db_path = os.path.join(CURRENT_DIR, "edutech.db")
    init_db(db_path)
    print(f"Database initialized at: {db_path}")
