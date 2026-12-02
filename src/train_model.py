from pathlib import Path
import copy
import time

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from prepare_model import (
    WasteDataset,
    TRAIN_TRANSFORM,
    EVAL_TRANSFORM,
    CLASSES,
    build_model,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "output"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    if training:
        # =====================================================================
        # INFERENCE 1: FREEZING BACKBONE & BATCHNORM PRESERVATION
        # Keeping model.features.eval() freezes the pretrained ImageNet feature
        # extractor and its BatchNorm running statistics. On a small dataset 
        # (~2,500 images), this prevents "catastrophic forgetting" and ensures 
        # only the 6-class linear classification head learns new weights.
        # =====================================================================
        model.features.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for batch_number, (images, labels) in enumerate(loader, start=1):
            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

            if training and batch_number % 30 == 0:
                print(
                    f"  Training batch {batch_number}/{len(loader)}",
                    flush=True,
                )

    return total_loss / total, correct / total


def main():
    torch.manual_seed(42)

    train_dataset = WasteDataset("train", TRAIN_TRANSFORM)
    val_dataset = WasteDataset("val", EVAL_TRANSFORM)

    train_loader = DataLoader(
        train_dataset, batch_size=16, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False, num_workers=0
    )

    model = build_model()

    # =====================================================================
    # INFERENCE 2: LOSS FUNCTION & ADAPTIVE OPTIMIZATION
    # CrossEntropyLoss combines LogSoftmax with Negative Log Likelihood,
    # heavily penalizing overconfident false predictions.
    # Adam (lr=0.001) provides per-parameter adaptive momentum, allowing
    # rapid, stable convergence on a CPU without complex LR scheduling.
    # =====================================================================
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.classifier.parameters(), lr=0.001
    )

    max_epochs = 10
    patience = 3
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    best_val_accuracy = 0.0
    no_improvement = 0
    history = []
    start_time = time.perf_counter()

    print("Training MobileNetV3-Small on CPU...", flush=True)

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.perf_counter()
        print(f"\nEpoch {epoch}/{max_epochs}", flush=True)

        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
            "epoch_seconds": time.perf_counter() - epoch_start,
        })

        print(
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_accuracy:.2%}\n"
            f"Val loss: {val_loss:.4f} | "
            f"Val accuracy: {val_accuracy:.2%}",
            flush=True,
        )

        # =====================================================================
        # INFERENCE 3: CHECKPOINTING BY VALIDATION LOSS, NOT TRAINING ACCURACY
        # The best model checkpoint is saved strictly when validation loss reaches
        # a new minimum. Training accuracy can be falsely inflated by memorizing 
        # image backgrounds; tracking validation loss guarantees true generalization.
        # =====================================================================
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improvement = 0

            # Save immediately so the best weights are preserved.
            torch.save(
                {
                    "model_state_dict": best_state,
                    "classes": CLASSES,
                    "model_name": "mobilenet_v3_small",
                    "best_epoch": best_epoch,
                    "val_loss": best_val_loss,
                    "val_accuracy": best_val_accuracy,
                },
                MODEL_DIR / "best_waste_model.pth",
            )
            print("Best model saved.", flush=True)
        else:
            no_improvement += 1

        pd.DataFrame(history).to_csv(
            OUTPUT_DIR / "training_history.csv", index=False
        )

        # =====================================================================
        # INFERENCE 4: EARLY STOPPING AS REGULARIZATION
        # If validation loss fails to improve for 3 consecutive epochs (patience=3),
        # training halts early. This prevents parameter divergence, saves CPU cycles,
        # and stops the classifier head from overfitting to the training split.
        # =====================================================================
        if no_improvement >= patience:
            print("Stopping early: validation loss stopped improving.")
            break

    duration = time.perf_counter() - start_time

    checkpoint = {
        "model_state_dict": best_state,
        "classes": CLASSES,
        "model_name": "mobilenet_v3_small",
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "val_loss": best_val_loss,
        "val_accuracy": best_val_accuracy,
        "training_seconds": duration,
        "training_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "torch_version": str(torch.__version__),
    }
    torch.save(checkpoint, MODEL_DIR / "best_waste_model.pth")

    print("\nTraining complete!")
    print(f"Best epoch: {best_epoch}")
    print(f"Validation accuracy at best epoch: {best_val_accuracy:.2%}")
    print(f"Training time: {duration / 60:.1f} minutes")
    print("Saved: models/best_waste_model.pth")
    print("Saved: output/training_history.csv")


if __name__ == "__main__":
    main()