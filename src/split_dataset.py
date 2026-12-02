from pathlib import Path
import csv
import random
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "dataset-resized"
SPLIT_DIR = PROJECT_DIR / "data" / "splits"
SPLIT_DIR.mkdir(exist_ok=True)

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}
rng = random.Random(42)
records = []

for label in CLASSES:
    images = sorted(
        path for path in (DATA_DIR / label).iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )
    rng.shuffle(images)

    # Approximately 70% training, 15% validation, 15% test.
    n_val = round(len(images) * 0.15)
    n_test = round(len(images) * 0.15)

    groups = {
        "val": images[:n_val],
        "test": images[n_val:n_val + n_test],
        "train": images[n_val + n_test:],
    }

    for split, paths in groups.items():
        for path in paths:
            records.append({
                "image_path": path.relative_to(PROJECT_DIR).as_posix(),
                "label": label,
                "split": split,
            })

# Check that each file belongs to exactly one set.
image_paths = [row["image_path"] for row in records]
assert len(image_paths) == len(set(image_paths)), "Repeated image paths!"

manifest_path = SPLIT_DIR / "split_manifest.csv"

with manifest_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file, fieldnames=["image_path", "label", "split"]
    )
    writer.writeheader()
    writer.writerows(records)

counts = Counter(row["split"] for row in records)

for split in ["train", "val", "test"]:
    print(f"{split}: {counts[split]} images")

print(f"Total: {len(records)} images")
print(f"Split manifest saved to: {manifest_path}")