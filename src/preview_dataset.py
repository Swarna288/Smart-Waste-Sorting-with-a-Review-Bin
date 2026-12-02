from pathlib import Path
import random

import matplotlib.pyplot as plt
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "dataset-resized"
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}
rng = random.Random(42)

# Show three images from each class.
fig, axes = plt.subplots(6, 3, figsize=(10, 15))

for row, label in enumerate(CLASSES):
    paths = sorted(
        path for path in (DATA_DIR / label).iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )
    samples = rng.sample(paths, 3)

    for column, path in enumerate(samples):
        with Image.open(path) as image:
            axes[row, column].imshow(image.convert("RGB"))

        axes[row, column].set_title(f"{label}\n{path.name}")
        axes[row, column].axis("off")

fig.suptitle("TrashNet: Sample Images", fontsize=16)
fig.tight_layout(rect=(0, 0, 1, 0.97))

output_path = OUTPUT_DIR / "dataset_preview.png"
fig.savefig(output_path, dpi=150)
print(f"Preview saved to: {output_path}")

plt.show()