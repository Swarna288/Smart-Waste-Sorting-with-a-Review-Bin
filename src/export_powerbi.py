from pathlib import Path
import sqlite3

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "output"
EXPORT_DIR = OUTPUT_DIR / "powerbi"
DB_PATH = PROJECT_DIR / "data" / "waste_sorting.db"


def main():
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Evaluation data: known labels allow accuracy measurement.
    evaluation_tables = []

    sources = [
        ("test_predictions.csv", "TrashNet test"),
        ("phone_test_predictions.csv", "External-image test"),
    ]

    for filename, source_name in sources:
        path = OUTPUT_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation file: {path}")

        table = pd.read_csv(path)

        # Recalculate correctness from labels.
        table["is_correct"] = (
            table["actual_label"] == table["predicted_label"]
        ).astype(int)

        table["is_auto_sort"] = (
            table["decision"] == "auto_sort"
        ).astype(int)

        table["needs_review"] = (
            table["decision"] == "review"
        ).astype(int)

        table["dataset_source"] = source_name

        evaluation_tables.append(table[[
            "dataset_source",
            "image_path",
            "actual_label",
            "predicted_label",
            "confidence",
            "decision",
            "is_correct",
            "is_auto_sort",
            "needs_review",
        ]])

    evaluation = pd.concat(evaluation_tables, ignore_index=True)

    evaluation.to_csv(
        EXPORT_DIR / "evaluation_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Operational records: do not assume unreviewed predictions are correct.
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Missing database: {DB_PATH}")

    with sqlite3.connect(DB_PATH) as connection:
        records = pd.read_sql_query("""
            SELECT
                id, created_at, filename,
                predicted_material, confidence,
                review_threshold, decision,
                reviewed_label, reviewed_at
            FROM predictions
            ORDER BY id
        """, connection)

    records["is_reviewed"] = records["reviewed_label"].notna().astype(int)

    records["pending_review"] = (
        (records["decision"] == "review")
        & records["reviewed_label"].isna()
    ).astype(int)

    # Blank for unreviewed records, rather than incorrectly marking them wrong.
    agreement = pd.Series(
        pd.NA, index=records.index, dtype="Int64"
    )
    reviewed = records["reviewed_label"].notna()

    agreement.loc[reviewed] = (
        records.loc[reviewed, "predicted_material"]
        == records.loc[reviewed, "reviewed_label"]
    ).astype(int)

    records["agrees_with_reviewer"] = agreement

    records.to_csv(
        EXPORT_DIR / "sorting_records.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Evaluation rows: {len(evaluation)}")
    print(f"API prediction records: {len(records)}")
    print(f"Files saved in: {EXPORT_DIR}")


if __name__ == "__main__":
    main()