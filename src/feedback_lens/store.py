"""SQLite storage for raw feedback and everything the pipeline derives from it.

Tables (one SQLite file, data/feedback.db):
    feedback     raw input (generated or imported). Never modified.
    truth        ground truth for evaluation only. The app and the agent never read it.
    clean        PII-scrubbed text, duplicate and injection flags         ← pipeline/clean.py
    labels       sentiment, topics, language, summary per item            ← pipeline/classify.py
    themes       discovered clusters with LLM-written names                ← pipeline/themes.py
    assignments  item → theme, plus 2-D coordinates for the scatter plot   ← pipeline/themes.py
    alerts       topic spikes per week                                     ← pipeline/trends.py
    runs         log of every pipeline step: items, seconds, cost          ← pipeline/run.py

Every derived table can be rebuilt from `feedback`, so the pipeline is safe to re-run.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager

from feedback_lens.config import settings

DERIVED_SCHEMA = """
CREATE TABLE IF NOT EXISTS clean (
    feedback_id INTEGER PRIMARY KEY, clean_text TEXT, pii_count INTEGER,
    duplicate_of INTEGER, injection_flag INTEGER);
CREATE TABLE IF NOT EXISTS labels (
    feedback_id INTEGER PRIMARY KEY, language TEXT, sentiment TEXT, sentiment_score REAL,
    topics TEXT, urgency TEXT, summary_en TEXT, suspicious INTEGER,
    model TEXT, prompt_version TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS themes (
    theme_id INTEGER PRIMARY KEY, label TEXT, description TEXT, keywords TEXT, size INTEGER,
    negative_share REAL);
CREATE TABLE IF NOT EXISTS assignments (feedback_id INTEGER PRIMARY KEY, theme_id INTEGER, x REAL, y REAL);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, week TEXT, topic TEXT, negative_count INTEGER,
    expected REAL, robust_z REAL, top_country TEXT, top_country_share REAL);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT, step TEXT, items INTEGER,
    seconds REAL, cost_usd REAL, model TEXT, note TEXT);
"""


@contextmanager
def connect(readonly: bool = False):
    """Open the database. Read-only mode is used by the agent's tools (defence in depth)."""
    if readonly:
        conn = sqlite3.connect(f"file:{settings.db_path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    else:
        conn = sqlite3.connect(settings.db_path, check_same_thread=False)
        conn.executescript(DERIVED_SCHEMA)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        if not readonly:
            conn.commit()
    finally:
        conn.close()


def counts() -> dict[str, int]:
    """How far the pipeline got: rows per table (shown on the Pipeline page)."""
    if not settings.db_path.exists():
        return {}
    with connect() as conn:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("feedback", "clean", "labels", "themes", "alerts")}


def log_run(step: str, items: int, seconds: float, cost: float = 0.0, model: str = "", note: str = "") -> None:
    from datetime import datetime
    with connect() as conn:
        conn.execute("INSERT INTO runs (started_at, step, items, seconds, cost_usd, model, note) VALUES (?,?,?,?,?,?,?)",
                     (datetime.now().isoformat(timespec="seconds"), step, items, round(seconds, 1), round(cost, 5),
                      model, note))
