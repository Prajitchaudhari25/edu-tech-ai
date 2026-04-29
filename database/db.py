import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterable, Optional

DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "edutech.db")


def resolve_db_path() -> str:
    """Resolve writable DB path for local and serverless environments."""
    env_path = os.getenv("EDUTECH_DB_PATH")
    if env_path:
        return env_path

    # Vercel serverless filesystem is read-only except /tmp.
    if os.getenv("VERCEL"):
        return "/tmp/edutech.db"

    return DEFAULT_DB_PATH


DB_PATH = resolve_db_path()


@contextmanager
def get_connection(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str = DB_PATH) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_progress (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                quiz_score REAL NOT NULL,
                attention_score REAL NOT NULL,
                recommended_courses TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def save_student_progress(
    student_id: str,
    quiz_score: float,
    attention_score: float,
    recommended_courses: Iterable,
    db_path: str = DB_PATH,
    created_at: Optional[str] = None,
) -> int:
    if not student_id:
        raise ValueError("student_id is required")

    created_at = created_at or datetime.now(timezone.utc).isoformat()
    courses_json = json.dumps(list(recommended_courses), ensure_ascii=True)

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO student_progress (student_id, quiz_score, attention_score, recommended_courses, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (student_id, float(quiz_score), float(attention_score), courses_json, created_at),
        )
        return int(cursor.lastrowid)
