from pathlib import Path

import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

PROJECT_DIR = Path(__file__).resolve().parents[1]
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASSES)}

WEIGHTS = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1

# Training images get small random variations.
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# Validation and test preprocessing stays consistent.
EVAL_TRANSFORM = WEIGHTS.transforms()


class WasteDataset(Dataset):
    def __init__(self, split, transform):
        manifest = pd.read_csv(
            PROJECT_DIR / "data" / "splits" / "split_manifest.csv"
        )
        self.rows = manifest[manifest["split"] == split].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image_path = PROJECT_DIR / row["image_path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        label = CLASS_TO_INDEX[row["label"]]
        return image, label


def build_model(pretrained=True):
    model = models.mobilenet_v3_small(
        weights=WEIGHTS if pretrained else None
    )

    # Initially train the classifier while keeping image features fixed.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    input_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(input_features, len(CLASSES))
    return model


def main():
    torch.manual_seed(42)

    train_dataset = WasteDataset("train", TRAIN_TRANSFORM)
    val_dataset = WasteDataset("val", EVAL_TRANSFORM)

    loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0,  # Simple setup for Windows.
    )

    images, labels = next(iter(loader))

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

    model = build_model()
    model.eval()

    with torch.inference_mode():
        outputs = model(images)

    print("Model output shape:", outputs.shape)
    print("Model setup successful!")


if __name__ == "__main__":
    main()