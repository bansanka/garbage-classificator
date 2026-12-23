# Garbage Classificator

## Overview

Garbage Classificator is an image classification project for household waste.
Given an image, the model predicts one of six categories: cardboard, glass,
metal, paper, plastic and trash, together with its confidence score. The goal is
to support automatic waste sorting based on images.

The [TrashNet dataset](https://github.com/garythung/trashnet) contains 2,527
labelled images. Images are converted to RGB, resized to 224 × 224 and normalized
using ImageNet statistics. The dataset is split into training, validation and
test sets (70/15/15%) with a fixed random seed.

The model is ResNet18 with ImageNet pretraining, trained using PyTorch Lightning,
the AdamW optimizer and cross-entropy loss. Validation accuracy is used to select
the best checkpoint, and the test set is used to evaluate the selected model.

## Setup

Install Git and [uv](https://docs.astral.sh/uv/). Python 3.14 is managed by uv.
Training supports CPU and CUDA 12.8. TensorRT and Triton require a compatible
NVIDIA GPU and driver. Run all commands from the repository root.

```bash
git clone https://github.com/bansanka/garbage-classificator.git
cd garbage-classificator
uv sync --locked
uv run pre-commit install
uv run pre-commit run -a
```

### Data and model storage

DVC stores data in `.dvc-storage/data` and models in `.dvc-storage/models`.
Training and inference use the local dataset and restore it via DVC. If the local
remote is empty, the project extracts the local archive
`.dvc-storage/trashnet.zip` or downloads it once from the
[dataset release](https://github.com/bansanka/garbage-classificator/releases/tag/dataset-v1).
The archive is verified using SHA-256. To infer on another machine, train there or
copy the model remote from the training machine. The dataset and model files are
tracked through `dataset.dvc` and `models.dvc`.

## Train

1. Start MLflow in a separate terminal:

   ```bash
   uv run mlflow server --host 127.0.0.1 --port 8080
   ```

2. Then train with PyTorch Lightning:

   ```bash
   uv run garbage-classificator
   ```

   The command prepares the dataset, creates the three data splits, trains the
   model for up to 15 epochs and evaluates the best checkpoint on the test set.
   Early stopping monitors validation loss with a patience of three epochs.

Data download and preprocessing are automatic. Override Hydra parameters if needed:

```bash
uv run garbage-classificator training.epochs=2 data.batch_size=32
```

To explicitly run training on the CPU, use `training.accelerator=cpu`.

### Configuration and results

Configuration files are in `src/garbage_classificator/configs` and are grouped
by data, model, training and inference. Hydra overrides can be passed to any
command from the terminal.

After training, the following files are available:

- `models/best.ckpt` — best Lightning checkpoint.
- `models/classes.txt` — class names in model output order.
- `plots/` — training and validation loss and accuracy plots.
- `lightning_logs/` — local training metrics.

Open [MLflow](http://127.0.0.1:8080) and select the `garbage-classification`
experiment to view recorded metrics, hyperparameters, Git commit and plots.

## Infer

After training or restoring the models from DVC, run a prediction using PyTorch:

```bash
uv run garbage-classificator action=predict inference.image=dataset/glass/glass1.jpg
```

The command prints the predicted class and confidence, for example `glass (99.9%)`.
You can replace `inference.image` with the path to any image.

### ONNX and TensorRT

```bash
uv run garbage-classificator action=export
uv sync --locked --extra tensorrt
uv run --extra tensorrt garbage-classificator action=tensorrt
uv run --extra tensorrt garbage-classificator action=predict inference.backend=tensorrt inference.image=dataset/glass/glass1.jpg
```

The export command creates and validates `models/model.onnx`. The TensorRT command
builds `models/model.engine` from ONNX and compares its logits with PyTorch output.
Both files are tracked through DVC. The last command runs inference on the GPU
using the generated TensorRT engine.

### Triton Inference Server

Triton serves the model using its TensorRT backend over HTTP. Start it after
training the model. The first launch installs or downloads the required runtime.

On Windows (PowerShell):

```powershell
.\scripts\start_triton_windows.ps1
```

The script installs Triton 2.54.0 locally, builds a compatible TensorRT 10.8
engine from the checkpoint and starts the server. It uses an isolated Python
3.12 environment for the server-compatible runtime. Triton uses HTTP port 8005.
MLflow uses port 8080. If port 8005 is occupied,
start the script with `-HttpPort 8006` and add
`inference.triton_url=http://127.0.0.1:8006` to the prediction command.

On Linux with Docker and NVIDIA Container Toolkit:

```bash
uv run garbage-classificator action=export
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
  -e PYTHONPATH=/workspace/src nvcr.io/nvidia/tensorrt:25.01-py3 \
  python3 -c "from pathlib import Path; from garbage_classificator.engine_builder import build_engine; Path('models/triton-linux.engine').write_bytes(build_engine(Path('models/model.onnx'), 1024))"
uv run garbage-classificator action=triton_prepare inference.engine=models/triton-linux.engine
uv run dvc add models
uv run dvc push models.dvc -r model-storage
docker run --rm --gpus all -p 127.0.0.1:8005:8000 \
  -v "$PWD/triton_model_repository:/models:ro" \
  nvcr.io/nvidia/tritonserver:25.01-py3 tritonserver --model-repository=/models
```

Send a prediction request from another terminal:

```bash
uv run garbage-classificator action=predict inference.backend=triton inference.image=dataset/glass/glass1.jpg
```

Model readiness: http://127.0.0.1:8005/v2/models/garbage_classifier/ready.
Rebuild TensorRT engines after retraining or changing the GPU, runtime or OS.
