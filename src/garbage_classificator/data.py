from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import torch
from dvc.exceptions import CheckoutError, DownloadError
from dvc.repo import Repo
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def download_data(directory, url):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        archive = Path(temporary) / "dataset.zip"
        urlretrieve(url, archive)
        with ZipFile(archive) as source:
            images = [
                name
                for name in source.namelist()
                if name.startswith("dataset-resized/") and name.endswith(".jpg")
            ]
            source.extractall(temporary, members=images)
        copytree(Path(temporary) / "dataset-resized", directory, dirs_exist_ok=True)


def prepare_data(config):
    directory = Path(config.directory)
    with Repo() as repo:
        if not directory.exists():
            if Path(f"{directory}.dvc").exists():
                try:
                    repo.pull(targets=[f"{directory}.dvc"], remote="data-storage")
                except CheckoutError, DownloadError:
                    download_data(directory, config.url)
                    repo.add(str(directory))
            else:
                download_data(directory, config.url)
        if not Path(f"{directory}.dvc").exists():
            repo.add(str(directory))
        repo.push(targets=[f"{directory}.dvc"], remote="data-storage")
    return directory


def build_transform(config):
    return transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def build_loaders(config):
    dataset = datasets.ImageFolder(
        prepare_data(config), transform=build_transform(config)
    )
    train_n = int(config.train_fraction * len(dataset))
    val_n = int(config.val_fraction * len(dataset))
    test_n = len(dataset) - train_n - val_n
    train_ds, val_ds, test_ds = random_split(
        dataset,
        [train_n, val_n, test_n],
        generator=torch.Generator().manual_seed(config.seed),
    )
    loaders = [
        DataLoader(
            subset,
            batch_size=config.batch_size,
            shuffle=index == 0,
            num_workers=config.num_workers,
        )
        for index, subset in enumerate((train_ds, val_ds, test_ds))
    ]
    return (*loaders, dataset.classes)
