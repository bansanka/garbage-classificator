import argparse
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from garbage_classificator.data import build_loaders
from garbage_classificator.model import GarbageClassifier


def main():
    parser = argparse.ArgumentParser(description="Train garbage image classifier")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/Garbage classification/Garbage classification"),
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    train_loader, val_loader, test_loader, classes, _ = build_loaders(args.data)
    print(f"Classes: {classes}; CUDA available: {torch.cuda.is_available()}")
    model = GarbageClassifier(num_classes=len(classes))
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=3, mode="min"),
            ModelCheckpoint(monitor="val_acc", mode="max", save_top_k=1),
        ],
    )
    trainer.fit(model, train_loader, val_loader)
    trainer.test(model, dataloaders=test_loader, ckpt_path="best")


if __name__ == "__main__":
    main()
