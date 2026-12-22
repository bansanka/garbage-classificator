import importlib

BYTES_PER_MIB = 1024**2


def get_tensorrt():
    try:
        return importlib.import_module("tensorrt")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Install the TensorRT Python runtime for the target server."
        ) from error


def build_engine(onnx_path, workspace_mib):
    trt = get_tensorrt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
        raise RuntimeError("ONNX parsing failed: " + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_mib * BYTES_PER_MIB
    )
    config.clear_flag(trt.BuilderFlag.TF32)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed.")
    return bytes(serialized)
