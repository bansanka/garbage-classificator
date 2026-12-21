from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

IMAGE_SIZE = 224
BATCH_SIZE = 32


def build_loaders(data_dir: Path, seed: int = 42):
    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    train_n = int(0.7 * len(dataset))
    val_n = int(0.15 * len(dataset))
    test_n = len(dataset) - train_n - val_n
    train_ds, val_ds, test_ds = random_split(
        dataset,
        [train_n, val_n, test_n],
        generator=torch.Generator().manual_seed(seed),
    )
    loaders = [
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0),
        DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=0),
    ]
    return (*loaders, dataset.classes, transform)
