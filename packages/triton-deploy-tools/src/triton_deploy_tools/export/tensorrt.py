"""Inspect the optional TensorRT SDK boundary before publishing a serving contract."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from triton_deploy_tools._optional import sdk
from triton_deploy_tools.models import TritonDataType, TritonTensorSpec


def _plan_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    # Ultralytics prepends a length-prefixed JSON metadata object to .engine files.
    # Triton expects the raw serialized plan instead of this application header.
    header_length = int.from_bytes(data[:4], byteorder="little", signed=True)
    if 0 < header_length < len(data) - 4 and data[4:5] == b"{":
        metadata: object = json.loads(data[4 : header_length + 4])
        if not isinstance(metadata, dict):
            raise ValueError("Invalid TensorRT export metadata")
        return data[header_length + 4 :]
    return data


def _validate_input_capacity(
    engine: Any,  # noqa: ANN401 - opaque optional TensorRT SDK boundary.
    spec: TritonTensorSpec,
    max_batch_size: int,
    image_shape: tuple[int, int, int],
) -> None:
    if len(spec.dims) != len(image_shape) + 1:
        raise ValueError(f"TensorRT input {spec.name} is not an image tensor")
    expected_batch = -1 if max_batch_size else 1
    if spec.dims[0] != expected_batch:
        raise ValueError("TensorRT input batch dimension does not match serving configuration")
    for actual, expected in zip(spec.dims[1:], image_shape, strict=True):
        if actual not in {-1, expected}:
            raise ValueError("TensorRT input dimensions do not match the requested image shape")
    if max_batch_size:
        # Triton uses profile zero unless another profile is explicitly configured.
        minimum, _, maximum = engine.get_tensor_profile_shape(spec.name, 0)
        if int(minimum[0]) > 1 or int(maximum[0]) < max_batch_size:
            raise ValueError("TensorRT profile does not cover the requested batch range")
        for lower, upper, expected in zip(minimum[1:], maximum[1:], image_shape, strict=True):
            if not int(lower) <= expected <= int(upper):
                raise ValueError("TensorRT profile does not cover the requested image shape")
    spec.dims = [expected_batch, *image_shape]


def inspect_tensorrt_model(
    engine_path: Path,
    *,
    max_batch_size: int,
    image_shape: tuple[int, int, int],
) -> tuple[bytes, list[TritonTensorSpec], list[TritonTensorSpec]]:
    """Read actual I/O and reject engines unable to serve the advertised batch range.

    Supports the TensorRT tensor API used by the supported Triton profiles. The
    optional SDK stays within deployment tooling; no runtime dependency is added.
    """
    trt = sdk("tensorrt", "export")
    plan = _plan_bytes(engine_path)
    diagnostics = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(diagnostics)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise ValueError("TensorRT could not deserialize the exported engine")
    inputs: list[TritonTensorSpec] = []
    outputs: list[TritonTensorSpec] = []
    data_types = {"float16": TritonDataType.TYPE_FP16, "float32": TritonDataType.TYPE_FP32}
    for index in range(int(engine.num_io_tensors)):
        name = str(engine.get_tensor_name(index))
        dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name))).name
        if dtype not in data_types:
            raise ValueError(f"Unsupported TensorRT YOLO tensor dtype: {dtype}")
        spec = TritonTensorSpec(
            name=name,
            data_type=data_types[dtype],
            dims=[int(value) for value in engine.get_tensor_shape(name)],
        )
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            _validate_input_capacity(engine, spec, max_batch_size, image_shape)
            inputs.append(spec)
        else:
            outputs.append(spec)
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("YOLO serving requires exactly one input and one output tensor")
    return plan, inputs, outputs
