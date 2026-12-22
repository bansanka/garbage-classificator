import subprocess
from pathlib import Path

import lightning as L
import matplotlib.pyplot as plt
import pandas as pd
from dvc.repo import Repo
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger
from omegaconf import OmegaConf

from garbage_classificator.data import build_loaders
from garbage_classificator.model import GarbageClassifier


def save_plots(metrics_path, plots_dir):
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(metrics_path)
    for metric in ("train_loss", "val_loss", "val_acc", "train_acc"):
        values = metrics.dropna(subset=[metric])
        figure, axis = plt.subplots()
        axis.plot(values["epoch"], values[metric])
        axis.set(xlabel="Epoch", ylabel=metric)
        figure.savefig(plots_dir / f"{metric}.png")
        plt.close(figure)


def train(config):
    L.seed_everything(config.data.seed, workers=True)
    train_loader, val_loader, test_loader, classes = build_loaders(config.data)
    model = GarbageClassifier(
        num_classes=len(classes), lr=config.model.lr, pretrained=config.model.pretrained
    )
    model_dir = Path(config.training.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(
        dirpath=model_dir,
        filename="best",
        monitor="val_acc",
        mode="max",
        save_top_k=1,
        enable_version_counter=False,
    )
    csv_logger = CSVLogger("lightning_logs")
    logger = MLFlowLogger(
        experiment_name=config.experiment, tracking_uri=config.tracking_uri
    )
    logger.log_hyperparams(OmegaConf.to_container(config, resolve=True))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    logger.experiment.set_tag(logger.run_id, "mlflow.source.git.commit", commit)
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    logger.experiment.set_tag(logger.run_id, "git.dirty", str(bool(dirty)).lower())
    trainer = L.Trainer(
        max_epochs=config.training.epochs,
        accelerator=config.training.accelerator,
        devices=config.training.devices,
        logger=[logger, csv_logger],
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=config.training.patience),
            checkpoint,
        ],
    )
    trainer.fit(model, train_loader, val_loader)
    trainer.test(model, dataloaders=test_loader, ckpt_path="best")
    (model_dir / "classes.txt").write_text("\n".join(classes), encoding="utf-8")
    plots_dir = Path(config.training.plots_dir)
    save_plots(Path(csv_logger.log_dir) / "metrics.csv", plots_dir)
    logger.experiment.log_artifacts(logger.run_id, str(plots_dir), "plots")
    with Repo() as repo:
        repo.add(str(model_dir))
        repo.push(targets=[f"{model_dir}.dvc"], remote="model-storage")
