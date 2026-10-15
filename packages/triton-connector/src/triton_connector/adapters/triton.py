"""Asynchronous encoded-JPEG Triton boundary and explicit prediction decoders."""

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from triton_contracts.errors import PermanentError, RetryableError
from triton_contracts.events import ModelResult, ModelTarget, Value
from triton_contracts.models import ModelSpec
from tritonclient import grpc
from tritonclient.grpc import aio
from tritonclient.utils import InferenceServerException

DETECTION_RANK = 2
DETECTION_COLUMNS = 6


class InferInput(Protocol):
    """Encoded-image SDK input boundary."""

    def set_data_from_numpy(self, data: NDArray[np.uint8]) -> None:
        """Bind one encoded image."""
        ...


class InferResponse(Protocol):
    """Tensor extraction boundary."""

    def get_response(self, *, as_json: bool = True) -> object:
        """Return response identity including the exact served model version."""
        del as_json
        raise NotImplementedError

    def as_numpy(self, name: str) -> NDArray[np.generic] | None:
        """Read one declared tensor."""
        ...


class GrpcClient(Protocol):
    """Typed subset of Triton's asynchronous gRPC client."""

    async def get_model_metadata(self, model_name: str, model_version: str = "", *, as_json: bool = True) -> object:
        """Read metadata for contract validation."""
        del model_name, model_version, as_json
        raise NotImplementedError

    async def get_model_config(self, model_name: str, model_version: str = "", *, as_json: bool = True) -> object:
        """Read the batching contract."""
        del model_name, model_version, as_json
        raise NotImplementedError

    async def infer(
        self,
        model_name: str,
        inputs: Sequence[InferInput],
        *,
        model_version: str,
        outputs: Sequence[object],
        client_timeout: float,
    ) -> InferResponse:
        """Perform an independently allocated request."""
        del model_name, inputs, model_version, outputs, client_timeout
        raise NotImplementedError

    async def get_inference_statistics(
        self, model_name: str = "", model_version: str = "", *, as_json: bool = True
    ) -> object:
        """Read cumulative per-model statistics."""
        del model_name, model_version, as_json
        raise NotImplementedError

    async def close(self) -> None:
        """Close channels owned by this adapter."""
        ...


def create_grpc_client(endpoint: str) -> GrpcClient:
    """Isolate Triton's untyped constructor from runtime contracts."""
    factory = cast("Callable[..., object]", aio.InferenceServerClient)
    return cast("GrpcClient", factory(url=endpoint))


def _input(spec: ModelSpec, jpeg: bytes) -> InferInput:
    data: NDArray[np.uint8] = np.frombuffer(jpeg, dtype=np.uint8)
    if spec.max_batch_size or spec.input_shape == (1, -1):
        data = data.reshape(1, -1)
    factory = cast("Callable[..., object]", grpc.InferInput)
    result = cast("InferInput", factory(spec.input_name, list(data.shape), "UINT8"))
    result.set_data_from_numpy(data)
    return result


def _output(name: str) -> object:
    factory = cast("Callable[..., object]", grpc.InferRequestedOutput)
    return factory(name)


class PredictionDecoder(Protocol):
    """Extension point for explicitly configured model output protocols."""

    def validate_metadata(self, spec: ModelSpec, metadata: Mapping[str, object]) -> None:
        """Validate the custom output tensor contract before inference."""
        ...

    def decode(self, spec: ModelSpec, target: ModelTarget, output: NDArray[np.generic]) -> ModelResult:
        """Decode the declared output without guessing its semantics."""
        ...


class DefaultPredictionDecoder:
    """Decode original-pixel Nx6 detections or every classification class."""

    def validate_metadata(self, spec: ModelSpec, metadata: Mapping[str, object]) -> None:
        """Require a floating tensor with the explicit standard decoder shape."""
        if spec.kind not in {"detection", "classification"}:
            raise PermanentError("custom model kind requires a custom prediction decoder")
        output_tensor = _tensor(metadata, "outputs", spec.output_name)
        if output_tensor.get("datatype") not in {"FP16", "FP32", "FP64"}:
            raise PermanentError("output metadata must declare a floating-point tensor")
        output_shape = _tensor_shape(output_tensor)
        expected_rank = (2 if spec.kind == "detection" else 1) + bool(spec.max_batch_size)
        if len(output_shape) != expected_rank:
            raise PermanentError("output metadata rank differs from prediction decoder contract")
        if spec.kind == "detection" and output_shape[-1] != DETECTION_COLUMNS:
            raise PermanentError("detection metadata must declare six output columns")

    def decode(self, spec: ModelSpec, target: ModelTarget, output: NDArray[np.generic]) -> ModelResult:
        """Validate rank, numeric values and explicit output semantics."""
        if spec.kind not in {"detection", "classification"}:
            raise PermanentError("custom model kind requires a custom prediction decoder")
        if output.dtype.kind != "f":
            raise PermanentError("model output must be a floating-point tensor")
        values = output.astype(np.float64)
        if spec.max_batch_size:
            if values.ndim == 0 or values.shape[0] != 1:
                raise PermanentError("expected exactly one output batch")
            values = values[0]
        if not bool(np.isfinite(values).all()):
            raise PermanentError("model output contains nonfinite values")
        predictions = self._detections(spec, values) if spec.kind == "detection" else self._classes(spec, values)
        return ModelResult(target.model, target.version or spec.version, spec.kind, predictions)

    @staticmethod
    def _detections(spec: ModelSpec, values: NDArray[np.float64]) -> tuple[Mapping[str, Value], ...]:
        if values.ndim != DETECTION_RANK or values.shape[1] != DETECTION_COLUMNS:
            raise PermanentError("detection output must have shape Nx6: original xyxy, score, class")
        predictions: list[Mapping[str, Value]] = []
        for row in values:
            x1, y1, x2, y2, confidence, class_value = (float(value) for value in row)
            class_id = int(class_value)
            if class_value != class_id or class_id < 0 or x2 < x1 or y2 < y1 or not 0 <= confidence <= 1:
                raise PermanentError("invalid detection coordinates, score or class")
            predictions.append(
                {
                    "xyxy": [x1, y1, x2, y2],
                    "confidence": confidence,
                    "class_id": class_id,
                    "label": spec.labels.get(class_id, str(class_id)),
                }
            )
        return tuple(predictions)

    @staticmethod
    def _classes(spec: ModelSpec, values: NDArray[np.float64]) -> tuple[Mapping[str, Value], ...]:
        if values.ndim != 1 or values.size == 0:
            raise PermanentError("classification output must be a nonempty class vector")
        if spec.classification_logits:
            exponentials = np.exp(values - values.max())
            values = exponentials / exponentials.sum()
        elif bool(((values < 0) | (values > 1)).any()) or not bool(np.isclose(values.sum(), 1, atol=1e-4)):
            raise PermanentError("classification probabilities must lie in [0,1] and sum to one")
        return tuple(
            {"class_id": index, "label": spec.labels.get(index, str(index)), "confidence": float(value)}
            for index, value in enumerate(values)
        )


def json_mapping(value: object) -> Mapping[str, object]:
    """Validate an opaque SDK JSON object at the infrastructure boundary."""
    if not isinstance(value, dict):
        raise PermanentError("Triton JSON response must be an object")
    return cast("Mapping[str, object]", value)


def _tensor_shape(tensor: Mapping[str, object]) -> list[int]:
    # Protobuf JSON encodes int64 dimensions as decimal strings. Accept SDKs
    # returning native integers too, but never coerce floats or booleans.
    shape = tensor.get("shape")
    if not isinstance(shape, list):
        raise PermanentError("tensor metadata must declare a shape list")
    dimensions: list[int] = []
    for dimension in cast("list[object]", shape):
        if isinstance(dimension, bool) or not isinstance(dimension, (int, str)):
            raise PermanentError("tensor dimensions must be integers")
        try:
            value = int(dimension)
        except ValueError as error:
            raise PermanentError("tensor dimensions must be decimal integers") from error
        if value < -1:
            raise PermanentError("tensor dimensions must be nonnegative or -1")
        dimensions.append(value)
    return dimensions


def _tensor(metadata: Mapping[str, object], field: str, name: str) -> Mapping[str, object]:
    items = metadata.get(field)
    if not isinstance(items, list):
        raise PermanentError(f"Triton metadata missing {field}")
    for item in cast("list[object]", items):
        tensor = json_mapping(item)
        if tensor.get("name") == name:
            return tensor
    raise PermanentError(f"Triton metadata missing tensor {name}")


def translate_triton_error(error: InferenceServerException) -> RuntimeError | PermanentError:
    """Translate SDK failures into application retry and terminal categories."""
    status = str(cast("object", error.status())).upper()
    if any(code in status for code in ("UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "INTERNAL")):
        return RetryableError(str(error))
    return PermanentError(str(error))


class TritonInferenceClient:
    """Reuse async channels, keeping request tensors isolated across concurrent calls."""

    def __init__(
        self,
        specs: Sequence[ModelSpec] | Mapping[str, ModelSpec],
        *,
        clients: Mapping[str, GrpcClient] | None = None,
        decoder: PredictionDecoder | None = None,
        own_clients: bool | None = None,
    ) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        self.specs = dict(specs) if isinstance(specs, Mapping) else {spec.name: spec for spec in specs}
        if len(self.specs) != len(specs):
            raise ValueError("model names must be unique")
        self.clients = (
            dict(clients)
            if clients is not None
            else {
                endpoint: create_grpc_client(endpoint) for endpoint in {spec.endpoint for spec in self.specs.values()}
            }
        )
        self.own_clients = clients is None if own_clients is None else own_clients
        self.decoder = decoder or DefaultPredictionDecoder()
        self._validated: set[tuple[str, str]] = set()
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    async def _validate(self, alias: str, spec: ModelSpec, version: str, client: GrpcClient) -> None:
        key = (alias, version)
        async with self._locks.setdefault(key, asyncio.Lock()):
            if key in self._validated:
                return
            metadata = json_mapping(await client.get_model_metadata(spec.name, version, as_json=True))
            config = json_mapping(await client.get_model_config(spec.name, version, as_json=True))
            configuration = json_mapping(config.get("config", config))
            if int(cast("int | str", configuration.get("max_batch_size", 0))) != spec.max_batch_size:
                raise PermanentError("manifest max_batch_size differs from Triton configuration")
            if metadata.get("name") != spec.name:
                raise PermanentError("Triton metadata model name differs from manifest")
            versions = metadata.get("versions")
            if version and (not isinstance(versions, list) or version not in versions):
                raise PermanentError("requested model version is absent from metadata")
            input_tensor = _tensor(metadata, "inputs", spec.input_name)
            shape = _tensor_shape(input_tensor)
            expected_shape = list(spec.input_shape) if spec.input_shape else ([-1, -1] if spec.max_batch_size else [-1])
            if input_tensor.get("datatype") != "UINT8" or shape != expected_shape:
                raise PermanentError(
                    "encoded JPEG input must be UINT8 with dynamic encoded length and declared batching"
                )
            if spec.output_shape is not None:
                tensor = _tensor(metadata, "outputs", spec.output_name)
                if _tensor_shape(tensor) != list(spec.output_shape):
                    raise PermanentError("output metadata shape differs from explicit manifest shape")
            self.decoder.validate_metadata(spec, metadata)
            self._validated.add(key)

    async def infer(self, target: ModelTarget, jpeg: bytes) -> ModelResult:
        """Validate the target once and decode one DALI encoded-image response."""
        spec = self.specs.get(target.model)
        if spec is None:
            raise PermanentError(f"unknown model: {target.model}")
        if not jpeg:
            raise PermanentError("encoded image is empty")
        version = target.version or spec.version
        client = self.clients[spec.endpoint]
        started = time.perf_counter()
        try:
            async with asyncio.timeout(spec.timeout_s):
                await self._validate(target.model, spec, version, client)
                response = await client.infer(
                    spec.name,
                    [_input(spec, jpeg)],
                    model_version=version,
                    outputs=[_output(spec.output_name)],
                    client_timeout=spec.timeout_s,
                )
        except InferenceServerException as error:
            raise translate_triton_error(error) from error
        except (TimeoutError, ConnectionError, OSError) as error:
            raise RetryableError(str(error)) from error
        output = response.as_numpy(spec.output_name)
        if output is None:
            raise PermanentError("Triton response omitted declared output")
        if spec.output_shape is not None and (
            output.ndim != len(spec.output_shape)
            or any(
                expected not in (-1, actual) for expected, actual in zip(spec.output_shape, output.shape, strict=True)
            )
        ):
            raise PermanentError("response tensor shape differs from explicit manifest shape")
        identity = json_mapping(response.get_response(as_json=True))
        served_name, served_version = identity.get("model_name"), identity.get("model_version")
        if (
            not isinstance(served_name, str)
            or served_name != spec.name
            or not isinstance(served_version, str)
            or not served_version
        ):
            raise PermanentError("Triton response omitted or changed served model identity")
        if version and served_version != version:
            raise PermanentError("Triton returned a different model version")
        decoded = self.decoder.decode(spec, ModelTarget(served_name, served_version), output)
        return ModelResult(
            decoded.model,
            decoded.version,
            decoded.kind,
            decoded.predictions,
            decoded.error,
            (time.perf_counter() - started) * 1000,
        )

    async def close(self) -> None:
        """Close channels only when this adapter owns their lifecycle."""
        if self.own_clients:
            for client in self.clients.values():
                await client.close()
