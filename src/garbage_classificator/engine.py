import torch

from garbage_classificator.engine_builder import get_tensorrt

INPUT_NAME = "images"
OUTPUT_NAME = "logits"


def infer_engine(serialized, images):
    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT requires an NVIDIA GPU with CUDA available.")
    trt = get_tensorrt()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    if engine is None:
        raise RuntimeError("TensorRT could not load the engine.")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("TensorRT could not create an execution context.")

    images = images.to(device="cuda", dtype=torch.float32).contiguous()
    if tuple(images.shape) != tuple(engine.get_tensor_shape(INPUT_NAME)):
        raise ValueError(f"Unexpected TensorRT input shape: {tuple(images.shape)}")
    output = torch.empty(
        tuple(context.get_tensor_shape(OUTPUT_NAME)),
        device=images.device,
        dtype=torch.float32,
    )
    context.set_tensor_address(INPUT_NAME, images.data_ptr())
    context.set_tensor_address(OUTPUT_NAME, output.data_ptr())

    stream = torch.cuda.Stream(device=images.device)
    stream.wait_stream(torch.cuda.current_stream(images.device))
    if not context.execute_async_v3(stream.cuda_stream):
        raise RuntimeError("TensorRT inference failed.")
    stream.synchronize()
    return output.cpu()
