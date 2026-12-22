import json
from pathlib import Path
from shutil import copyfile
from urllib.request import Request, urlopen

import torch

from garbage_classificator.engine import INPUT_NAME, OUTPUT_NAME


def prepare_repository(config, engine, classes):
    model_dir = Path(config.inference.triton_repository) / config.inference.triton_model
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)
    copyfile(engine, version_dir / "model.plan")
    size = config.data.image_size
    (model_dir / "config.pbtxt").write_text(
        f'''name: "{config.inference.triton_model}"
platform: "tensorrt_plan"
max_batch_size: 0
input [
  {{
    name: "{INPUT_NAME}"
    data_type: TYPE_FP32
    dims: [1, 3, {size}, {size}]
  }}
]
output [
  {{
    name: "{OUTPUT_NAME}"
    data_type: TYPE_FP32
    dims: [1, {len(classes)}]
  }}
]
instance_group [{{ kind: KIND_GPU }}]
''',
        encoding="utf-8",
    )
    print(f"Triton model repository prepared at {model_dir.parent}")


def infer_triton(config, images):
    url = (
        f"{config.inference.triton_url.rstrip('/')}/v2/models/"
        f"{config.inference.triton_model}"
    )
    with urlopen(f"{url}/ready", timeout=config.inference.triton_timeout) as response:
        if response.status != 200:
            raise RuntimeError("The Triton model is not ready.")
    payload = {
        "inputs": [
            {
                "name": INPUT_NAME,
                "shape": list(images.shape),
                "datatype": "FP32",
                "data": images.flatten().tolist(),
            }
        ],
        "outputs": [{"name": OUTPUT_NAME}],
    }
    request = Request(
        f"{url}/infer",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=config.inference.triton_timeout) as response:
        result = json.load(response)
    output = result["outputs"][0]
    if output["name"] != OUTPUT_NAME or output["datatype"] != "FP32":
        raise RuntimeError("Unexpected Triton model output.")
    return torch.tensor(output["data"], dtype=torch.float32).reshape(output["shape"])
