from pathlib import Path
from datetime import datetime, timezone
import sqlite3

PROJECT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_DIR / "data" / "waste_sorting.db"


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT,
                image_bytes BLOB NOT NULL,
                predicted_material TEXT NOT NULL,
                confidence REAL NOT NULL,
                review_threshold REAL NOT NULL,
                decision TEXT NOT NULL,
                reviewed_label TEXT,
                reviewed_at TEXT
            )
        """)


def save_prediction(filename, image_bytes, result):
    with sqlite3.connect(DB_PATH) as connection:
        cursor = connection.execute("""
            INSERT INTO predictions (
                created_at, filename, image_bytes,
                predicted_material, confidence,
                review_threshold, decision
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now(timezone.utc).isoformat(),
            filename,
            image_bytes,
            result["predicted_material"],
            result["confidence"],
            result["review_threshold"],
            result["decision"],
        ))

        return cursor.lastrowid
    
def get_predictions(limit=50):
    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT
                id, created_at, filename,
                predicted_material, confidence,
                review_threshold, decision,
                reviewed_label, reviewed_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]

def get_pending_reviews(limit=50):
    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT
                id, created_at, filename,
                predicted_material, confidence, decision
            FROM predictions
            WHERE decision = 'review'
              AND reviewed_label IS NULL
            ORDER BY id ASC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]


def save_review(prediction_id, reviewed_label):
    reviewed_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(DB_PATH) as connection:
        cursor = connection.execute("""
            UPDATE predictions
            SET reviewed_label = ?, reviewed_at = ?
            WHERE id = ? AND reviewed_label IS NULL
        """, (reviewed_label, reviewed_at, prediction_id))

        if cursor.rowcount == 0:
            exists = connection.execute(
                "SELECT id FROM predictions WHERE id = ?",
                (prediction_id,),
            ).fetchone()

            if exists is None:
                return None

            raise ValueError("This prediction has already been reviewed.")

    return {
        "prediction_id": prediction_id,
        "reviewed_label": reviewed_label,
        "reviewed_at": reviewed_at,
    }

def get_prediction_image(prediction_id):
    with sqlite3.connect(DB_PATH) as connection:
        row = connection.execute(
            "SELECT image_bytes FROM predictions WHERE id = ?",
            (prediction_id,),
        ).fetchone()

        return row[0] if row else None