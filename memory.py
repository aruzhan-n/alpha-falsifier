"""
ALPHA MEMORY — the system's real memory (a SQLite database).
Stores every tested hypothesis and its verdict BETWEEN runs.
The main goal: keep the system from re-investigating ideas that were already rejected.
"""
import sqlite3
from datetime import datetime

DB_PATH = "data/alpha_memory.db"

def signal_id(signal):
    """A unique ID for a hypothesis derived from its contents. Same signal -> same ID."""
    return f"{signal['feature']}|{signal['op']}|{signal['threshold']}"

def connect():
    """Opens the database and creates the table if it does not exist yet."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            signal_id   TEXT PRIMARY KEY,   -- unique key: duplicates are impossible
            feature     TEXT,
            op          TEXT,
            threshold   REAL,
            is_sharpe   REAL,
            oos_sharpe  REAL,
            survived    INTEGER,            -- 1 = survived, 0 = false alpha
            tested_at   TEXT                -- when it was tested
        )
    """)
    conn.commit()
    return conn

def already_tested(conn, signal):
    """Is this hypothesis already in memory? (a fast check by ID)"""
    cur = conn.execute("SELECT 1 FROM experiments WHERE signal_id = ?", (signal_id(signal),))
    return cur.fetchone() is not None

def record(conn, signal, is_sharpe, oos_sharpe, survived):
    """Record the verdict. INSERT OR REPLACE = if the ID already exists, update it."""
    conn.execute("""
        INSERT OR REPLACE INTO experiments
        (signal_id, feature, op, threshold, is_sharpe, oos_sharpe, survived, tested_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (signal_id(signal), signal["feature"], signal["op"], float(signal["threshold"]),
          float(is_sharpe), float(oos_sharpe), int(survived),
          datetime.now().isoformat(timespec="seconds")))
    conn.commit()

def get_verdict(conn, signal):
    """Return the stored verdict for a hypothesis, or None if it hasn't been tested."""
    cur = conn.execute(
        "SELECT is_sharpe, oos_sharpe, survived FROM experiments WHERE signal_id = ?",
        (signal_id(signal),))
    return cur.fetchone()

def all_experiments(conn):
    """All tested hypotheses with verdicts — to show the agent its past experience."""
    cur = conn.execute("""
        SELECT feature, op, threshold, is_sharpe, oos_sharpe, survived
        FROM experiments ORDER BY oos_sharpe DESC
    """)
    return cur.fetchall()

def stats(conn):
    """A summary over the entire memory."""
    cur = conn.execute("SELECT COUNT(*), SUM(survived) FROM experiments")
    total, survived = cur.fetchone()
    return {"total": total or 0, "survived": survived or 0}

def survivors(conn):
    """List of surviving hypotheses."""
    cur = conn.execute("""
        SELECT feature, op, threshold, is_sharpe, oos_sharpe
        FROM experiments WHERE survived = 1
        ORDER BY oos_sharpe DESC
    """)
    return cur.fetchall()
