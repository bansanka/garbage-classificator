import argparse
from pathlib import Path

import torch
from PIL import Image

from garbage_classificator.data import build_loaders
from garbage_classificator.model import GarbageClassifier


def main():
    parser = argparse.ArgumentParser(description="Predict garbage class for an image")
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/Garbage classification/Garbage classification"),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    _, _, _, classes, transform = build_loaders(args.data)
    model = GarbageClassifier.load_from_checkpoint(
        args.checkpoint, num_classes=len(classes)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    image = transform(Image.open(args.image).convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = model(image).softmax(dim=1)[0]
    index = probabilities.argmax().item()
    print(f"{classes[index]} ({probabilities[index].item():.1%})")


if __name__ == "__main__":
    main()
