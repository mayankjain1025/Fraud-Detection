# src/db.py
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("predictions.db")


def init_db(db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id INTEGER UNIQUE NOT NULL,
                day INTEGER NOT NULL,
                transaction_amt REAL NOT NULL,
                prob_fraud REAL NOT NULL,
                raw_decision TEXT NOT NULL,
                final_decision TEXT NOT NULL,
                is_holdout INTEGER NOT NULL,
                model_version TEXT NOT NULL,
                scored_at TEXT NOT NULL,
                label INTEGER DEFAULT NULL,
                label_backfilled_at TEXT DEFAULT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_day ON predictions(day)"
        )
        conn.commit()


def log_prediction(
    transaction_id: int,
    day: int,
    transaction_amt: float,
    prob_fraud: float,
    raw_decision: str,
    final_decision: str,
    is_holdout: bool,
    model_version: str,
    db_path: Path = DB_PATH,
) -> None:
    scored_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO predictions (
                transaction_id, day, transaction_amt, prob_fraud,
                raw_decision, final_decision, is_holdout, model_version, scored_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transaction_id,
                day,
                transaction_amt,
                prob_fraud,
                raw_decision,
                final_decision,
                int(is_holdout),
                model_version,
                scored_at,
            ),
        )
        conn.commit()