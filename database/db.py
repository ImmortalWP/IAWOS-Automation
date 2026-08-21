# database/db.py

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "iawos.db")

def get_connection():
    return sqlite3.connect(DB_PATH)

def init_db():
    """Create all tables on first run."""
    conn = get_connection()
    cur = conn.cursor()

    # Table 1: sessions — tracks workflow sessions
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            workflow_type   TEXT NOT NULL,
            start_time      TEXT NOT NULL,
            end_time        TEXT,
            duration_seconds INTEGER,
            completed_flag  INTEGER DEFAULT 0
        )
    """)

    # Table 2: commands — logs every voice command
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

    conn.commit()
    conn.close()
    print("[DB] Database initialized successfully.")


if __name__ == "__main__":
    init_db()
