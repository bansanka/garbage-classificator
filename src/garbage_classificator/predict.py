from pathlib import Path

import onnx
import torch
from dvc.repo import Repo
from PIL import Image

from garbage_classificator.data import build_transform, prepare_data
from garbage_classificator.engine import (
    INPUT_NAME,
    OUTPUT_NAME,
    infer_engine,
)
from garbage_classificator.engine_builder import build_engine
from garbage_classificator.model import GarbageClassifier
from garbage_classificator.triton import infer_triton, prepare_repository


def restore_model_file(config, path):
    if not path.exists():
        with Repo() as repo:
            repo.pull(
                targets=[f"{config.training.model_dir}.dvc"], remote="model-storage"
            )
    return path


def store_model(config):
    with Repo() as repo:
        repo.add(config.training.model_dir)
        repo.push(targets=[f"{config.training.model_dir}.dvc"], remote="model-storage")


def load_model(config):
    checkpoint = restore_model_file(config, Path(config.inference.checkpoint))
    return GarbageClassifier.load_from_checkpoint(
        checkpoint, pretrained=False, map_location="cpu"
    ).eval()


def predict(config):
    prepare_data(config.data)
    with Image.open(config.inference.image) as image:
        images = build_transform(config.data)(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        if config.inference.backend == "pytorch":
            logits = load_model(config)(images)
        elif config.inference.backend == "tensorrt":
            engine = restore_model_file(config, Path(config.inference.engine))
            logits = infer_engine(engine.read_bytes(), images)
        elif config.inference.backend == "triton":
            logits = infer_triton(config, images)
        else:
            raise ValueError(f"Unknown inference backend: {config.inference.backend}")
        probabilities = logits.softmax(dim=1)[0]
    classes = Path(config.inference.checkpoint).with_name("classes.txt")
    classes = (
        restore_model_file(config, classes).read_text(encoding="utf-8").splitlines()
    )
    index = probabilities.argmax().item()
    print(f"{classes[index]} ({probabilities[index].item():.1%})")


def export(config):
    prepare_data(config.data)
    model = load_model(config)
    size = config.data.image_size
    output = Path(config.inference.onnx)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.model,
        torch.zeros(1, 3, size, size),
        str(output),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(output))
    store_model(config)
    return model


def tensorrt(config):
    model = export(config)
    serialized = build_engine(
        Path(config.inference.onnx), config.inference.workspace_mib
    )
    size = config.data.image_size
    images = torch.randn(
        1, 3, size, size, generator=torch.Generator().manual_seed(config.data.seed)
    )
    with torch.inference_mode():
        expected = model(images)
        actual = infer_engine(serialized, images)
    torch.testing.assert_close(
        actual,
        expected,
        rtol=config.inference.validation_rtol,
        atol=config.inference.validation_atol,
    )
    print(f"Maximum logit difference: {(actual - expected).abs().max().item():.6g}")
    engine = Path(config.inference.engine)
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_bytes(serialized)
    store_model(config)
    print(f"TensorRT engine saved to {engine}")


def triton_prepare(config):
    engine = restore_model_file(config, Path(config.inference.engine))
    classes = Path(config.inference.checkpoint).with_name("classes.txt")
    classes = restore_model_file(config, classes)
    prepare_repository(config, engine, classes.read_text(encoding="utf-8").splitlines())
