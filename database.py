import os
import sqlite3
from datetime import datetime

DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history.db")


def init_db():
    conn = sqlite3.connect(DB)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            headline TEXT,
            verdict TEXT,
            final_score REAL,
            checked_at TEXT)"""
    )
    conn.commit()
    conn.close()


def save_check(headline: str, verdict: str, score: float):
    conn = sqlite3.connect(DB)
    conn.execute(
        "INSERT INTO checks (headline, verdict, final_score, checked_at) VALUES (?, ?, ?, ?)",
        (headline, verdict, score, datetime.now().strftime("%Y-%m-%d %H:%M")),
    )
    conn.commit()
    conn.close()


def get_history(limit: int = 50) -> list:
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT headline, verdict, final_score, checked_at FROM checks "
        "ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]