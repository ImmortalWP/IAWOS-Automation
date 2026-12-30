# database/db.py — SQLite persistence layer with safe concurrency & helpers

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta

DB_PATH = os.path.join(os.path.dirname(__file__), "iawos.db")

# Weights of the cumulative productivity score S = sum(w_j * D_j), D_j in hours
PRODUCTIVITY_WEIGHTS = {
    "STUDY_WORKFLOW": 1.0,
    "CODING_WORKFLOW": 1.0,
    "ASSIGNMENT_WORKFLOW": 0.9,
    "BREAK_WORKFLOW": 0.1,
}
# END_SESSION rows were written by early versions; they are not work sessions
_NOT_A_SESSION = "END_SESSION"
# No single session realistically lasts longer than this
MAX_SESSION_SECONDS = 12 * 3600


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


def end_session(
    session_id: int, completed: bool = True, db_path: str | None = None, paused_seconds: float = 0,
) -> int:
    """Close a session and return its duration in seconds, without the paused time."""
    now = datetime.now().isoformat()
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT start_time FROM sessions WHERE session_id=?",
            (session_id,),
        ).fetchone()
        duration = _compute_duration_seconds(row["start_time"], now) if row else 0
        duration = max(0, int(duration - paused_seconds))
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


def repair_sessions(db_path: str | None = None) -> int:
    """Fix sessions that the app never closed properly. Run once at startup.

    A session left open by a crash used to be closed days later with the whole gap
    counted as focus time. The real end is unknown, so the last command logged before
    the next session is used. That is the latest moment the session was surely active.
    """
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT session_id, start_time, end_time, duration_seconds FROM sessions ORDER BY session_id"
        ).fetchall()
        fixed = 0
        for i, row in enumerate(rows):
            start, end, duration = row["start_time"], row["end_time"], row["duration_seconds"]
            if end is not None and duration is None:
                duration = _compute_duration_seconds(start, end)
                if duration <= MAX_SESSION_SECONDS:
                    conn.execute(
                        "UPDATE sessions SET duration_seconds=? WHERE session_id=?", (duration, row["session_id"])
                    )
                    fixed += 1
                    continue
            if end is not None and duration <= MAX_SESSION_SECONDS:
                continue
            limit = (datetime.fromisoformat(start) + timedelta(seconds=MAX_SESSION_SECONDS)).isoformat()
            later = [r["start_time"] for r in rows[i + 1:] if r["start_time"] > start]
            if later:
                limit = min(limit, min(later))
            last = conn.execute(
                "SELECT MAX(timestamp) AS t FROM commands WHERE timestamp >= ? AND timestamp < ?", (start, limit)
            ).fetchone()["t"] or start
            conn.execute(
                "UPDATE sessions SET end_time=?, duration_seconds=?, completed_flag=0 WHERE session_id=?",
                (last, _compute_duration_seconds(start, last), row["session_id"]),
            )
            fixed += 1
        return fixed


def _hours_by_workflow(conn, since: str | None = None) -> dict[str, float]:
    where, args = "WHERE duration_seconds IS NOT NULL", []
    if since:
        where += " AND start_time >= ?"
        args.append(since)
    rows = conn.execute(
        f"SELECT workflow_type, SUM(duration_seconds) AS s FROM sessions {where} GROUP BY workflow_type", args
    ).fetchall()
    return {r["workflow_type"]: (r["s"] or 0) / 3600.0 for r in rows}


def get_productivity_score(today_only: bool = False, db_path: str | None = None) -> float:
    """Cumulative weighted productivity score over finished sessions."""
    since = datetime.now().strftime("%Y-%m-%d") if today_only else None
    with db_session(db_path) as conn:
        hours = _hours_by_workflow(conn, since)
    return sum(PRODUCTIVITY_WEIGHTS.get(wf, 0.0) * h for wf, h in hours.items())


# ── Per-device settings and usability survey (user_config table) ─────────────

def set_user_config(key: str, value: str, db_path: str | None = None) -> None:
    with db_session(db_path) as conn:
        conn.execute(
            "INSERT INTO user_config (config_key, config_value) VALUES (?, ?) "
            "ON CONFLICT(config_key) DO UPDATE SET config_value=excluded.config_value",
            (key, str(value)),
        )


def get_user_config(prefix: str = "", db_path: str | None = None) -> dict[str, str]:
    with db_session(db_path) as conn:
        rows = conn.execute("SELECT config_key, config_value FROM user_config ORDER BY config_key").fetchall()
    return {r["config_key"]: r["config_value"] for r in rows if r["config_key"].startswith(prefix)}


def sus_score(answers: list[int]) -> float:
    """System Usability Scale: ten answers from 1 to 5 give a score from 0 to 100."""
    if len(answers) != 10 or any(a not in (1, 2, 3, 4, 5) for a in answers):
        raise ValueError("SUS needs ten answers between 1 and 5.")
    return 2.5 * sum((a - 1) if i % 2 == 0 else (5 - a) for i, a in enumerate(answers))


def add_sus_response(answers: list[int], db_path: str | None = None) -> float:
    score = sus_score(answers)
    payload = json.dumps({"answers": answers, "score": score})
    set_user_config(f"sus_{datetime.now().isoformat()}", payload, db_path=db_path)
    return score


def get_sus_summary(db_path: str | None = None) -> tuple[int, float | None]:
    """Return (number of responses, mean score)."""
    scores = [json.loads(v)["score"] for v in get_user_config("sus_", db_path=db_path).values()]
    return len(scores), (sum(scores) / len(scores) if scores else None)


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
            WHERE workflow_type != ?
            GROUP BY workflow_type
            ORDER BY count DESC
            """,
            (_NOT_A_SESSION,),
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
                   COALESCE(SUM(CASE WHEN workflow_type != 'BREAK_WORKFLOW' THEN duration_seconds END), 0) AS total_sec
            FROM sessions
            WHERE start_time LIKE ? AND workflow_type != ?
            """,
            (like_pattern, _NOT_A_SESSION),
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
