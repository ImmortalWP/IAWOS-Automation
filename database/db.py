# database/db.py — SQLite persistence layer with safe concurrency & helpers

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "iawos.db")


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection configured for concurrent GUI/worker threads."""
    path = db_path or DB_PATH
    conn = sqlite3.connect(path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def db_session(db_path: str | None = None):
    """Context manager that commits on success, rolls back on error, and always closes."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | None = None):
    """Create all tables and performance indexes on first run."""
    with db_session(db_path) as conn:
        cur = conn.cursor()

        # Table 1: sessions — tracks workflow sessions
        cur.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_type    TEXT NOT NULL,
                start_time       TEXT NOT NULL,
                end_time         TEXT,
                duration_seconds INTEGER,
                completed_flag   INTEGER DEFAULT 0
            )
        """)

        # Table 2: commands — logs every voice/text command
        cur.execute("""
            CREATE TABLE IF NOT EXISTS commands (
                command_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_text         TEXT NOT NULL,
                predicted_intent TEXT NOT NULL,
                actual_intent    TEXT,
                confidence_score REAL,
                timestamp        TEXT NOT NULL
            )
        """)

        # Table 3: tasks — student task list
        cur.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                task_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                description TEXT NOT NULL,
                completed   INTEGER DEFAULT 0,
                due_date    TEXT,
                created_at  TEXT NOT NULL
            )
        """)

        # Table 4: user_config — per-device settings
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_config (
                config_key   TEXT PRIMARY KEY,
                config_value TEXT NOT NULL
            )
        """)

        # Indexes for fast dashboard / analytics queries
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sessions_start_time ON sessions(start_time)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sessions_workflow ON sessions(workflow_type)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_commands_timestamp ON commands(timestamp)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_tasks_completed ON tasks(completed)")

    print("[DB] Database initialized successfully.")


# ── Session helpers ──────────────────────────────────────────────────────────

def _compute_duration_seconds(start_iso: str, end_iso: str) -> int:
    try:
        start_dt = datetime.fromisoformat(start_iso)
        end_dt = datetime.fromisoformat(end_iso)
        return max(0, int((end_dt - start_dt).total_seconds()))
    except Exception:
        return 0


def start_session(workflow_type: str, db_path: str | None = None) -> int:
    """Insert a new workflow session row and return its session_id."""
    now = datetime.now().isoformat()
    with db_session(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO sessions (workflow_type, start_time) VALUES (?, ?)",
            (workflow_type, now),
        )
        return int(cur.lastrowid)


def end_session(session_id: int, completed: bool = True, db_path: str | None = None) -> int:
    """Close a session, compute duration_seconds, and return the duration."""
    now = datetime.now().isoformat()
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT start_time FROM sessions WHERE session_id=?",
            (session_id,),
        ).fetchone()
        duration = _compute_duration_seconds(row["start_time"], now) if row else 0
        conn.execute(
            """
            UPDATE sessions
            SET end_time=?, duration_seconds=?, completed_flag=?
            WHERE session_id=?
            """,
            (now, duration, int(bool(completed)), session_id),
        )
        return duration


def close_open_sessions(db_path: str | None = None) -> int:
    """Close all currently open sessions (used by END_SESSION) and return count closed."""
    now = datetime.now().isoformat()
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT session_id, start_time FROM sessions WHERE end_time IS NULL"
        ).fetchall()
        for row in rows:
            duration = _compute_duration_seconds(row["start_time"], now)
            conn.execute(
                """
                UPDATE sessions
                SET end_time=?, duration_seconds=?, completed_flag=1
                WHERE session_id=?
                """,
                (now, duration, row["session_id"]),
            )
        return len(rows)


def get_session_summary(db_path: str | None = None) -> list[dict]:
    """Return aggregate count and total duration grouped by workflow_type."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT workflow_type,
                   COUNT(*) AS count,
                   COALESCE(SUM(duration_seconds), 0) AS total_seconds,
                   SUM(CASE WHEN completed_flag=1 THEN 1 ELSE 0 END) AS completed_count
            FROM sessions
            GROUP BY workflow_type
            ORDER BY count DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_recent_sessions(limit: int = 50, db_path: str | None = None) -> list[dict]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT session_id, workflow_type, start_time, end_time,
                   duration_seconds, completed_flag
            FROM sessions
            ORDER BY session_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


# ── Command helpers ──────────────────────────────────────────────────────────

def log_command(
    raw_text: str,
    intent: str,
    confidence: float,
    db_path: str | None = None,
) -> int:
    now = datetime.now().isoformat()
    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO commands (raw_text, predicted_intent, confidence_score, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (raw_text, intent, float(confidence), now),
        )
        return int(cur.lastrowid)


def get_recent_commands(limit: int = 20, db_path: str | None = None) -> list[dict]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT command_id, raw_text, predicted_intent, actual_intent,
                   confidence_score, timestamp
            FROM commands
            ORDER BY command_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_today_stats(db_path: str | None = None) -> dict:
    """Compute today's dashboard statistics from SQLite."""
    today = datetime.now().strftime("%Y-%m-%d")
    like_pattern = f"{today}%"
    with db_session(db_path) as conn:
        session_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt,
                   COALESCE(SUM(duration_seconds), 0) AS total_sec
            FROM sessions
            WHERE start_time LIKE ?
            """,
            (like_pattern,),
        ).fetchone()

        cmd_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt,
                   AVG(confidence_score) AS avg_conf
            FROM commands
            WHERE timestamp LIKE ?
            """,
            (like_pattern,),
        ).fetchone()

        labeled_row = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN predicted_intent = actual_intent THEN 1 ELSE 0 END) AS correct
            FROM commands
            WHERE actual_intent IS NOT NULL AND actual_intent != ''
            """
        ).fetchone()

    accuracy = None
    if labeled_row and labeled_row["total"]:
        accuracy = labeled_row["correct"] / labeled_row["total"]

    return {
        "sessions_today": int(session_row["cnt"] or 0),
        "focused_seconds_today": int(session_row["total_sec"] or 0),
        "commands_today": int(cmd_row["cnt"] or 0),
        "avg_confidence_today": float(cmd_row["avg_conf"]) if cmd_row["avg_conf"] is not None else None,
        "accuracy": accuracy,
    }


# ── Task helpers ─────────────────────────────────────────────────────────────

def get_tasks(include_completed: bool = True, db_path: str | None = None) -> list[dict]:
    with db_session(db_path) as conn:
        if include_completed:
            rows = conn.execute(
                """
                SELECT task_id, description, completed, due_date, created_at
                FROM tasks
                ORDER BY completed ASC, task_id DESC
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT task_id, description, completed, due_date, created_at
                FROM tasks
                WHERE completed=0
                ORDER BY due_date ASC, task_id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]


def add_task(description: str, due_date: str | None = None, db_path: str | None = None) -> int:
    now = datetime.now().isoformat()
    with db_session(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO tasks (description, completed, due_date, created_at) VALUES (?, 0, ?, ?)",
            (description.strip(), due_date, now),
        )
        return int(cur.lastrowid)


def toggle_task(task_id: int, completed: bool, db_path: str | None = None) -> None:
    with db_session(db_path) as conn:
        conn.execute(
            "UPDATE tasks SET completed=? WHERE task_id=?",
            (int(bool(completed)), task_id),
        )


def delete_task(task_id: int, db_path: str | None = None) -> None:
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM tasks WHERE task_id=?", (task_id,))


if __name__ == "__main__":
    init_db()
