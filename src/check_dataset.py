from pathlib import Path
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "dataset-resized"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

total = 0
invalid_images = []

for label in CLASSES:
    folder = DATA_DIR / label

    if not folder.is_dir():
        raise FileNotFoundError(f"Missing class folder: {folder}")

    images = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )

    for path in images:
        try:
            with Image.open(path) as image:
                image.convert("RGB").load()
        except Exception as error:
            invalid_images.append((path, str(error)))

    total += len(images)
    print(f"{label}: {len(images)} images")

print(f"\nTotal images: {total}")
print(f"Unreadable images: {len(invalid_images)}")

for path, error in invalid_images:
    print(f"  {path.name}: {error}")