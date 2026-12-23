# Garbage Classificator

ResNet18 classifies household waste into six categories: cardboard, glass, metal,
paper, plastic and trash. The output is a class and confidence. The
[TrashNet dataset](https://github.com/garythung/trashnet) contains 2,527 labelled
images. The model uses ImageNet pretraining, 224 × 224 RGB images, AdamW and
cross-entropy loss. The seeded train/validation/test split is 70/15/15%.

## Setup

Install Git and [uv](https://docs.astral.sh/uv/). Python 3.14 is managed by uv.
Training supports CPU and CUDA 12.8; TensorRT and Triton require an NVIDIA GPU.

```bash
git clone https://github.com/bansanka/garbage-classificator.git
cd garbage-classificator
uv sync --locked
uv run pre-commit install
uv run pre-commit run -a
```

DVC stores data in `.dvc-storage/data` and models in `.dvc-storage/models`.
Training and inference use the local dataset and restore it via DVC. If the local
remote is empty, the project extracts the local archive
`.dvc-storage/trashnet.zip` or downloads it once from the
[dataset release](https://github.com/bansanka/garbage-classificator/releases/tag/dataset-v1).
The archive is verified using SHA-256. To infer on another machine, train there or
copy the model remote from the training machine.

## Train

Start MLflow in a separate terminal:

```bash
uv run mlflow server --host 127.0.0.1 --port 8080
```

Then train with PyTorch Lightning:

```bash
uv run garbage-classificator
```

Data download and preprocessing are automatic. Override Hydra parameters if needed:

```bash
uv run garbage-classificator training.epochs=2 data.batch_size=32
```

Configuration files are in `src/garbage_classificator/configs`. Training saves
the best checkpoint and class names in `models/`, four plots in `plots/`, and
logs metrics, hyperparameters and the Git commit to [MLflow](http://127.0.0.1:8080).

## Infer

```bash
uv run garbage-classificator action=predict inference.image=dataset/glass/glass1.jpg
```

### ONNX and TensorRT

```bash
uv run garbage-classificator action=export
uv sync --locked --extra tensorrt
uv run --extra tensorrt garbage-classificator action=tensorrt
uv run --extra tensorrt garbage-classificator action=predict inference.backend=tensorrt inference.image=dataset/glass/glass1.jpg
```

The commands save `models/model.onnx` and `models/model.engine` through DVC and
check the TensorRT logits against PyTorch.

### Triton Inference Server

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
