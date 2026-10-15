import asyncio
from collections.abc import Mapping, Sequence
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError
from triton_connector.adapters.triton import DefaultPredictionDecoder, GrpcClient, InferInput, TritonInferenceClient
from triton_contracts.errors import PermanentError, RetryableError
from triton_contracts.events import ModelResult, ModelTarget
from triton_contracts.models import ModelSpec
from tritonclient.utils import InferenceServerException


class Response:
    def __init__(self, output: NDArray[np.generic]) -> None:
        self.output = output

    def as_numpy(self, _name: str) -> NDArray[np.generic]:
        return self.output

    def get_response(self, *, as_json: bool = True) -> object:
        assert as_json
        return {"model_name": "actual", "model_version": "7"}


class Client:
    def __init__(self, output: NDArray[np.generic], *, batch: int = 0, kind: str = "detection") -> None:
        self.output = output
        self.batch = batch
        self.kind = kind
        self.metadata_calls = 0
        self.inputs: list[Sequence[InferInput]] = []
        self.error: Exception | None = None
        self.closed = False
        self.input_dtype = "UINT8"

    async def get_model_metadata(self, *_args: object, **_kwargs: object) -> object:
        self.metadata_calls += 1
        await asyncio.sleep(0)
        return {
            "name": "actual",
            "versions": ["7"],
            "inputs": [
                {"name": "INPUT_IMAGE", "datatype": self.input_dtype, "shape": [-1, -1] if self.batch else [-1]}
            ],
            "outputs": [
                {"name": "OUTPUT_DETECTIONS", "datatype": "FP32", "shape": [-1, -1, 6] if self.batch else [-1, 6]}
            ],
        }

    async def get_model_config(self, *_args: object, **_kwargs: object) -> object:
        return {"config": {"max_batch_size": self.batch}}

    async def infer(self, _model: str, inputs: Sequence[InferInput], **_kwargs: object) -> Response:
        self.inputs.append(inputs)
        await asyncio.sleep(0)
        if self.error is not None:
            raise self.error
        return Response(self.output)

    async def close(self) -> None:
        self.closed = True


def test_detection_preserves_original_pixels_and_all_detections() -> None:
    spec = ModelSpec(name="actual", labels={4: "object"})
    output = np.array([[10, 20, 300, 400, 0.75, 4], [0, 0, 1280, 720, 0.5, 0]], dtype=np.float32)
    result = DefaultPredictionDecoder().decode(spec, ModelTarget("actual", "7"), output)
    assert result.predictions[0]["xyxy"] == [10, 20, 300, 400]
    assert result.predictions[0]["label"] == "object"
    assert len(result.predictions) == 2


@pytest.mark.parametrize("logits", [True, False])
def test_classification_returns_all_classes(*, logits: bool) -> None:
    spec = ModelSpec(name="classify", kind="classification", classification_logits=logits)
    output = np.array([0.1, 0.2, 0.7] if not logits else [1000, 1001, 1002], dtype=np.float32)
    result = DefaultPredictionDecoder().decode(spec, ModelTarget("classify", "2"), output)
    assert [prediction["class_id"] for prediction in result.predictions] == [0, 1, 2]
    assert sum(float(prediction["confidence"]) for prediction in result.predictions) == pytest.approx(1)


@pytest.mark.parametrize(
    "output",
    [
        np.array([1, 2], dtype=np.float32),
        np.array([[0, 0, 1, 1, np.nan, 0]], dtype=np.float32),
        np.array([[0, 0, 1, 1, 0.9, 0.5]], dtype=np.float32),
    ],
)
def test_detection_rejects_invalid_outputs(output: NDArray[np.generic]) -> None:
    with pytest.raises(PermanentError):
        DefaultPredictionDecoder().decode(ModelSpec(name="actual"), ModelTarget("actual"), output)


@pytest.mark.parametrize("batch", [0, 4])
async def test_concurrent_async_inference_aliases_and_exact_version(batch: int) -> None:
    array = np.array([[10, 20, 30, 40, 0.9, 1]], dtype=np.float32)
    client = Client(array[None, ...] if batch else array, batch=batch)
    spec = ModelSpec(name="actual", max_batch_size=batch)
    inference = TritonInferenceClient({"alias": spec}, clients={spec.endpoint: cast("GrpcClient", client)})
    results = await asyncio.gather(
        *(inference.infer(ModelTarget("alias"), b"\xff\xd8" + bytes([i])) for i in range(10))
    )
    assert client.metadata_calls == 1
    assert all(result.model == "actual" and result.version == "7" for result in results)
    assert len({id(inputs[0]) for inputs in client.inputs}) == 10
    assert all(inputs[0].shape() == ([1, 3] if batch else [3]) for inputs in client.inputs)
    await inference.close()
    assert not client.closed


async def test_metadata_mismatch_and_sdk_failures() -> None:
    client = Client(np.zeros((0, 6), dtype=np.float32))
    spec = ModelSpec(name="actual")
    inference = TritonInferenceClient([spec], clients={spec.endpoint: cast("GrpcClient", client)}, own_clients=True)
    client.input_dtype = "FP32"
    with pytest.raises(PermanentError, match="UINT8"):
        await inference.infer(ModelTarget("actual"), b"jpeg")
    client.input_dtype = "UINT8"
    client.error = InferenceServerException("offline", status="StatusCode.UNAVAILABLE")
    with pytest.raises(RetryableError):
        await inference.infer(ModelTarget("actual"), b"jpeg")
    client.error = InferenceServerException("bad input", status="StatusCode.INVALID_ARGUMENT")
    with pytest.raises(PermanentError):
        await inference.infer(ModelTarget("actual"), b"jpeg")
    await inference.close()
    assert client.closed


async def test_custom_prediction_decoder_owns_output_metadata_contract() -> None:
    class Decoder:
        def validate_metadata(self, _spec: ModelSpec, metadata: Mapping[str, object]) -> None:
            assert metadata["name"] == "actual"

        def decode(self, _spec: ModelSpec, target: ModelTarget, output: NDArray[np.generic]) -> ModelResult:
            return ModelResult(target.model, target.version, "custom", ({"answer": int(output[0])},))

    client = Client(np.array([42], dtype=np.int32))
    spec = ModelSpec(name="actual", kind="custom")
    inference = TritonInferenceClient([spec], clients={spec.endpoint: cast("GrpcClient", client)}, decoder=Decoder())
    assert (await inference.infer(ModelTarget("actual"), b"jpeg")).predictions == ({"answer": 42},)


async def test_metadata_validation_is_isolated_by_alias_and_endpoint() -> None:
    good = Client(np.zeros((0, 6), dtype=np.float32))
    bad = Client(np.zeros((0, 6), dtype=np.float32))
    bad.input_dtype = "FP32"
    inference = TritonInferenceClient(
        {"good": ModelSpec(name="actual", endpoint="good"), "bad": ModelSpec(name="actual", endpoint="bad")},
        clients={"good": cast("GrpcClient", good), "bad": cast("GrpcClient", bad)},
    )
    await inference.infer(ModelTarget("good"), b"jpeg")
    with pytest.raises(PermanentError, match="UINT8"):
        await inference.infer(ModelTarget("bad"), b"jpeg")


async def test_metadata_request_uses_inference_deadline() -> None:
    class HungClient(Client):
        async def get_model_metadata(self, *_args: object, **_kwargs: object) -> object:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    client = HungClient(np.zeros((0, 6), dtype=np.float32))
    spec = ModelSpec(name="actual", timeout_s=0.01)
    inference = TritonInferenceClient([spec], clients={spec.endpoint: cast("GrpcClient", client)})
    async with asyncio.timeout(1):
        with pytest.raises(RetryableError):
            await inference.infer(ModelTarget("actual"), b"jpeg")


@pytest.mark.parametrize("batch", [0, 4])
async def test_protobuf_json_int64_dimensions_are_normalized(batch: int) -> None:
    class JsonClient(Client):
        async def get_model_metadata(self, *_args: object, **_kwargs: object) -> object:
            return {
                "name": "actual",
                "versions": ["7"],
                "inputs": [{"name": "INPUT_IMAGE", "datatype": "UINT8", "shape": ["-1", "-1"] if batch else ["-1"]}],
                "outputs": [
                    {
                        "name": "OUTPUT_DETECTIONS",
                        "datatype": "FP32",
                        "shape": ["-1", "-1", "6"] if batch else ["-1", "6"],
                    }
                ],
            }

    output = np.zeros((1, 0, 6) if batch else (0, 6), dtype=np.float32)
    client = JsonClient(output, batch=batch)
    spec = ModelSpec(name="actual", max_batch_size=batch, output_shape=(-1, -1, 6) if batch else (-1, 6))
    inference = TritonInferenceClient([spec], clients={spec.endpoint: cast("GrpcClient", client)})
    assert (await inference.infer(ModelTarget("actual"), b"jpeg")).predictions == ()


async def test_explicit_physical_jpeg_batch_preserves_unbatched_predictions() -> None:
    class DaliClient(Client):
        async def get_model_metadata(self, *_args: object, **_kwargs: object) -> object:
            return {
                "name": "actual",
                "versions": ["7"],
                "inputs": [{"name": "INPUT_IMAGE", "datatype": "UINT8", "shape": ["1", "-1"]}],
                "outputs": [{"name": "OUTPUT_DETECTIONS", "datatype": "FP32", "shape": ["-1", "6"]}],
            }

    client = DaliClient(np.array([[1, 2, 3, 4, 0.5, 0]], dtype=np.float32))
    spec = ModelSpec(name="actual", input_shape=(1, -1))
    inference = TritonInferenceClient([spec], clients={spec.endpoint: cast("GrpcClient", client)})
    jpeg = b"\xff\xd8\x00\xfe"
    result = await inference.infer(ModelTarget("actual"), jpeg)
    assert client.inputs[0][0].shape() == [1, len(jpeg)]
    assert client.inputs[0][0]._raw_content == jpeg
    assert result.predictions[0]["xyxy"] == [1, 2, 3, 4]


@pytest.mark.parametrize(("batch", "shape"), [(0, (2, -1)), (0, (-1, -1)), (0, (1, 1, -1)), (4, (1, -1))])
def test_manifest_rejects_ambiguous_or_multiple_encoded_images(batch: int, shape: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError, match="input_shape"):
        ModelSpec(name="actual", max_batch_size=batch, input_shape=shape)
