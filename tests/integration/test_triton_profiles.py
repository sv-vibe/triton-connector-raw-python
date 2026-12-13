"""Opt-in real GPU/DALI profiles using isolated containers and deterministic models.

Set RUN_TRITON_GPU=1 and optionally TRITON_DOCKER / TRITON_DOCKER_CONTEXT.
The fixture publishes only OS-allocated host ports and removes its own container.
"""

import asyncio
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import cv2
import msgpack
import numpy as np
import pytest
from PIL import Image
from redis.asyncio import Redis
from triton_connector.adapters.events import FileImageLoader, OutcomeCodec
from triton_connector.adapters.metrics import TritonMetricsSampler
from triton_connector.adapters.triton import TritonInferenceClient
from triton_connector.bootstrap.composition import run_application
from triton_connector.bootstrap.config import AppSettings
from triton_connector.policy.metrics import MetricsAccumulator
from triton_contracts.events import ImagePath, JpegBytes, ModelTarget
from triton_contracts.models import ModelSpec
from triton_deploy_tools._algorithms.classification.preprocessing import CenterCropPreprocessor
from triton_deploy_tools._algorithms.detection.preprocessing import LetterBoxPreprocessor
from triton_deploy_tools.export.worker import PROFILES, build_worker_pipeline
from triton_deploy_tools.models import TritonDataType
from tritonclient import grpc

pytestmark = [pytest.mark.gpu, pytest.mark.integration]

# The final pair exercises exact .5 resize dimensions and half-even rounding.
_IMAGE_SHAPES = ((640, 640), (321, 517), (911, 203), (137, 1001), (909, 2304), (2304, 909))

_DETECTION_MODEL = """import numpy as np
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            image = pb_utils.get_input_tensor_by_name(request, "images").as_numpy()
            assert image.shape == (1, 3, 640, 640)
            assert np.isfinite(image).all()
            output = np.array([[[160, 160, 480, 480, image[0, 0, 320, 320], 1]]], dtype=np.float32)
            responses.append(pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("output0", output)]))
        return responses
"""
_CLASSIFICATION_MODEL = """import numpy as np
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            image = pb_utils.get_input_tensor_by_name(request, "input").as_numpy()
            assert image.shape == (1, 3, 224, 224)
            output = image.mean(axis=(2, 3)).astype(np.float32)
            responses.append(pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("output", output)]))
        return responses
"""


def _write_model(root: Path, name: str, *, classification: bool = False, nms: bool = False, half: bool = False) -> None:
    model = root / name
    (model / "1").mkdir(parents=True)
    input_name, output_name = ("input", "output") if classification else ("images", "output0")
    side = 224 if classification else 640
    output_shape = "3" if classification else ("6, 2" if nms else "1, 6")
    dtype = "TYPE_FP16" if half else "TYPE_FP32"
    (model / "config.pbtxt").write_text(
        f'name: "{name}"\nbackend: "python"\nmax_batch_size: 8\n'
        f'input [{{ name: "{input_name}" data_type: {dtype} dims: [3, {side}, {side}] }}]\n'
        f'output [{{ name: "{output_name}" data_type: {dtype} dims: [{output_shape}] }}]\n'
        "dynamic_batching { preferred_batch_size: [8] max_queue_delay_microseconds: 100000 }\n"
        "instance_group [{ kind: KIND_CPU count: 1 }]\n",
    )
    script = _CLASSIFICATION_MODEL if classification else _DETECTION_MODEL
    if nms:
        script = script.replace(
            "np.array([[[160, 160, 480, 480, image[0, 0, 320, 320], 1]]], dtype=np.float32)",
            "np.array([[[320, 320], [320, 320], [320, 320], [320, 320], "
            "[0, 0], [image[0, 0, 320, 320], 0.30]]], dtype=np.float32)",
        )
    if half:
        script = script.replace("np.float32", "np.float16")
    (model / "1" / "model.py").write_text(script)


def _run(command: list[str], *arguments: str, data: bytes | None = None, allow_missing: bool = False) -> str:
    completed = subprocess.run(  # noqa: S603 - explicit opt-in Docker executable and task-owned arguments
        [*command, *arguments],
        input=data,
        capture_output=True,
        check=False,
        timeout=900,
    )
    if completed.returncode:
        if allow_missing and any(marker in completed.stderr for marker in (b"No such container", b"No such object")):
            return ""
        raise RuntimeError(f"Docker command {arguments[:2]} failed: {completed.stderr.decode(errors='replace')}")
    output = completed.stdout
    if arguments and arguments[0] == "logs":
        output += completed.stderr
    return output.decode(errors="replace")


def _copy_repository(command: list[str], container: str, root: Path) -> None:
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as stream:
        stream.add(root, arcname="models")
    _run(command, "cp", "-", f"{container}:/tmp", data=archive.getvalue())


def _write_half_pipeline(root: Path, profile: str) -> None:
    _write_model(root, "fixture_half", nms=True, half=True)
    build_worker_pipeline(
        root,
        "fixture_half",
        profile=profile,
        inference_input_dtype=TritonDataType.TYPE_FP16,
        inference_output_dtype=TritonDataType.TYPE_FP16,
    )


@pytest.fixture(scope="module", params=["25.03", "26.09"])
def triton_profile(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[str, ModelSpec, ModelSpec, ModelSpec, str]]:
    if os.environ.get("RUN_TRITON_GPU") != "1":
        pytest.skip("set RUN_TRITON_GPU=1 to run task-owned real Triton/DALI profiles")
    executable = os.environ.get("TRITON_DOCKER") or shutil.which("docker")
    if executable is None:
        pytest.fail("Docker executable required for explicitly requested GPU verification")
    command = [executable]
    if context := os.environ.get("TRITON_DOCKER_CONTEXT"):
        command.extend(["--context", context])
    profile = str(request.param)
    root = tmp_path_factory.mktemp("triton-models") / "models"
    _write_model(root, "fixture_detector")
    _write_model(root, "fixture_nms", nms=True)
    _write_half_pipeline(root, profile)
    _write_model(root, "fixture_classifier", classification=True)
    detector = build_worker_pipeline(root, "fixture_detector", profile=profile, end2end=True)
    nms = build_worker_pipeline(root, "fixture_nms", profile=profile)
    classifier = build_worker_pipeline(
        root, "fixture_classifier", profile=profile, kind="classification", num_classes=3
    )
    name = f"triton-bootstrap-gpu-{profile.replace('.', '')}-{uuid4().hex[:10]}"
    container = name
    try:
        container = _run(
            command,
            "create",
            "--name",
            name,
            "--label",
            "triton-bootstrap-owned=true",
            "--gpus",
            "all",
            "--shm-size",
            "1g",
            "-p",
            "127.0.0.1::8001",
            "-p",
            "127.0.0.1::8000",
            "-p",
            "127.0.0.1::8002",
            PROFILES[profile].server_image,
            "tritonserver",
            "--model-repository=/tmp/models",
            "--exit-on-error=true",
        ).strip()
        _copy_repository(command, container, root)
        _run(command, "start", container)
        ports = json.loads(_run(command, "inspect", "--format", "{{json .NetworkSettings.Ports}}", container))
        endpoint = "127.0.0.1:" + ports["8001/tcp"][0]["HostPort"]
        client = grpc.InferenceServerClient(endpoint)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            state = _run(command, "inspect", "--format", "{{.State.Running}}", container).strip()
            if state != "true":
                pytest.fail(_run(command, "logs", container))
            try:
                if client.is_server_ready(client_timeout=2):
                    break
            except grpc.InferenceServerException:
                pass
            time.sleep(0.5)
        else:
            pytest.fail("Triton readiness timeout:\n" + _run(command, "logs", container))
        (root.parent / "environment.json").write_text(
            json.dumps(
                {
                    "profile": profile,
                    "python_version": sys.version,
                    "client_version": version("tritonclient"),
                    "image": PROFILES[profile].server_image,
                    "image_id": _run(command, "inspect", "--format", "{{.Image}}", container).strip(),
                    "server_metadata": client.get_server_metadata(as_json=True),
                    "repository_sha256": {
                        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sorted(root.rglob("*"))
                        if path.is_file()
                    },
                    "model_metadata": {
                        spec.name: client.get_model_metadata(spec.name, as_json=True)
                        for spec in (detector, classifier, nms)
                    },
                },
                indent=2,
            )
        )
        client.close()
        yield (
            profile,
            detector.model_copy(update={"endpoint": endpoint, "timeout_s": 120}),
            classifier.model_copy(update={"endpoint": endpoint, "timeout_s": 120}),
            nms.model_copy(update={"endpoint": endpoint, "timeout_s": 120}),
            "http://127.0.0.1:" + ports["8002/tcp"][0]["HostPort"] + "/metrics",
        )
    finally:
        try:
            (root.parent / "container-state.json").write_text(
                _run(command, "inspect", "--format", "{{json .State}}", container)
            )
            logs = _run(command, "logs", container, allow_missing=True)
            (root.parent / "server.log").write_text(logs)
        finally:
            _run(command, "rm", "--force", container, allow_missing=True)


@pytest.mark.parametrize(("height", "width"), _IMAGE_SHAPES)
async def test_real_dali_bytes_paths_original_geometry_and_classification(
    triton_profile: tuple[str, ModelSpec, ModelSpec, ModelSpec, str],
    tmp_path: Path,
    height: int,
    width: int,
) -> None:
    _profile, detector, classifier, nms, _metrics_url = triton_profile
    array = np.empty((height, width, 3), dtype=np.uint8)
    array[:] = [80, 130, 190]
    image = tmp_path / "image.jpg"
    Image.fromarray(array).save(image, quality=100, subsampling=0)
    jpeg = image.read_bytes()
    inference = TritonInferenceClient({"detector": detector, "classifier": classifier, "nms": nms})
    try:
        loader = FileImageLoader()
        payloads = await asyncio.gather(loader.load(JpegBytes(jpeg)), loader.load(ImagePath(image)))
        results = await asyncio.gather(
            *(
                inference.infer(ModelTarget(alias), payload)
                for alias in ("detector", "classifier", "nms")
                for payload in payloads
            )
        )
        assert results[0].predictions == results[1].predictions
        assert results[2].predictions == results[3].predictions
        assert results[4].predictions == results[5].predictions == results[0].predictions
        assert results[0].version == results[2].version == "1"
        scale = min(640 / height, 640 / width)
        pad_top = (640 - round(height * scale)) // 2
        pad_left = (640 - round(width * scale)) // 2
        expected = [
            (160 - pad_left) / scale,
            (160 - pad_top) / scale,
            (480 - pad_left) / scale,
            (480 - pad_top) / scale,
        ]
        np.testing.assert_allclose(results[0].predictions[0]["xyxy"], expected, rtol=1e-5, atol=1e-4)
        assert len(results[2].predictions) == 3
        decoded = np.asarray(Image.open(image).convert("RGB"), dtype=np.float32)[0, 0]
        assert results[0].predictions[0]["confidence"] == pytest.approx(float(decoded[0]) / 255, abs=1e-4)
        logits = (decoded - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        actual = [prediction["confidence"] for prediction in results[2].predictions]
        np.testing.assert_allclose(actual, probabilities, rtol=1e-4, atol=1e-5)
        recorder = MetricsAccumulator()
        await TritonMetricsSampler(inference.clients, recorder).sample()
        stats = recorder.snapshot(1_800_000_000_000)
        assert any(metric.measure == "inference_count" and metric.value > 0 for metric in stats)
    finally:
        await inference.close()


async def test_live_redis_worker_triton_combined_outcomes_and_metrics(
    triton_profile: tuple[str, ModelSpec, ModelSpec, ModelSpec, str],
    redis_client: Redis,
    tmp_path: Path,
) -> None:
    profile, detector, classifier, _nms, metrics_url = triton_profile
    socket_path = redis_client.connection_pool.connection_kwargs["path"]
    settings = AppSettings.model_validate(
        {
            "redis_url": f"unix://{socket_path}",
            "models": {"detector": detector, "classifier": classifier},
            "routing": {"state_stream": "routing", "require_state": True},
            "side_streams": ["routing"],
            "metrics": {"interval_s": 0.05, "triton_metrics_urls": {profile: metrics_url}},
            "worker": {"read_block_ms": 25, "state_block_ms": 25, "drain_timeout_s": 5},
        }
    )
    await redis_client.xadd(
        "routing", {b"key": b"camera", b"value": msgpack.packb({"models": ["detector", "classifier"]})}
    )
    image = tmp_path / "odd-portrait.jpg"
    Image.new("RGB", (203, 911), color=(80, 130, 190)).save(image, quality=100, subsampling=0)
    originals = [
        {b"image_bytes": image.read_bytes(), b"metadata": msgpack.packb({"camera_id": "camera"}), b"\xff": b"\x00\xff"},
        {
            b"image_path": str(image).encode(),
            b"metadata": msgpack.packb({"camera_id": "camera"}),
            b"opaque": b"\x00extra",
        },
    ]
    identifiers = [await redis_client.xadd("images", fields) for fields in originals]
    stop = asyncio.Event()
    task = asyncio.create_task(run_application(settings, install_signal_handlers=False, stop=stop))
    try:
        async with asyncio.timeout(180):
            while await redis_client.xlen("predictions") < len(originals):
                if task.done():
                    task.result()
                await asyncio.sleep(0.05)
        stop.set()
        await asyncio.wait_for(task, timeout=10)
    finally:
        stop.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    outcomes = [OutcomeCodec.decode(fields[b"data"]) for _, fields in await redis_client.xrange("predictions")]
    by_identifier = {outcome.source.entry_id: outcome for outcome in outcomes}
    assert len(outcomes) == 2
    for identifier, fields in zip(identifiers, originals, strict=True):
        outcome = by_identifier[identifier.decode()]
        assert outcome.status == "completed"
        assert outcome.source.fields == fields
        assert outcome.routing_versions.get("routing")
        assert [result.model for result in outcome.results] == [detector.name, classifier.name]
        assert all(result.version == "1" and result.error is None for result in outcome.results)
        assert len(outcome.results[0].predictions) == 1
        assert len(outcome.results[1].predictions) == 3
    assert (await redis_client.xpending("images", settings.group))["pending"] == 0
    metrics = await redis_client.xrange("metrics")
    assert metrics
    assert all(set(fields) == {b"component", b"measure", b"ts", b"value"} for _, fields in metrics)
    assert all(int(fields[b"ts"]) > 1_000_000_000_000 for _, fields in metrics)
    assert any(fields[b"measure"] == b"completed" and float(fields[b"value"]) == 2 for _, fields in metrics)
    assert any(fields[b"measure"] == b"inference_count" and float(fields[b"value"]) > 0 for _, fields in metrics)
    assert any(fields[b"measure"] == b"nv_inference_request_success_total" for _, fields in metrics)


@pytest.mark.parametrize(("height", "width"), _IMAGE_SHAPES)
async def test_real_dali_nonuniform_pixels_geometry_and_native_preprocessing_parity(
    triton_profile: tuple[str, ModelSpec, ModelSpec, ModelSpec, str],
    tmp_path: Path,
    height: int,
    width: int,
) -> None:
    profile, detector, classifier, _nms, _metrics_url = triton_profile
    yy, xx = np.indices((height, width))
    gray = ((yy * 3 + xx * 5) % 190 + 30).astype(np.uint8)
    image = tmp_path / "nonuniform-grayscale.jpg"
    Image.fromarray(np.repeat(gray[:, :, None], 3, axis=2)).save(image, quality=100, subsampling=0)
    encoded = np.frombuffer(image.read_bytes(), dtype=np.uint8).reshape(1, -1)
    bgr = cv2.imread(str(image))
    expected_detection, scale, padding = LetterBoxPreprocessor().preprocess(bgr)
    expected_classification = CenterCropPreprocessor().preprocess(bgr)
    inference = TritonInferenceClient({"detector": detector, "classifier": classifier})
    try:

        async def preprocess(spec: ModelSpec, outputs: tuple[str, ...]) -> dict[str, np.ndarray]:
            request = grpc.InferInput("INPUT_0", list(encoded.shape), "UINT8")
            request.set_data_from_numpy(encoded)
            response = await inference.clients[spec.endpoint].infer(
                spec.name + "_preprocess",
                [request],
                model_version="1",
                outputs=[grpc.InferRequestedOutput(name) for name in outputs],
                client_timeout=120,
            )
            arrays = {name: response.as_numpy(name) for name in outputs}
            assert all(array is not None for array in arrays.values())
            return arrays

        detection = await preprocess(detector, ("OUTPUT_0", "SCALE", "PAD_LEFT", "PAD_TOP"))
        classification = await preprocess(classifier, ("OUTPUT_0",))
        # OpenCV and GPU interpolation may differ by one rounded uint8 intensity.
        np.testing.assert_allclose(detection["OUTPUT_0"], expected_detection, rtol=0, atol=1 / 255 + 1e-6)
        np.testing.assert_allclose(
            classification["OUTPUT_0"],
            expected_classification,
            rtol=0,
            atol=1 / (255 * 0.224) + 1e-6,
        )
        assert detection["OUTPUT_0"].shape == (1, 3, 640, 640)
        assert classification["OUTPUT_0"].shape == (1, 3, 224, 224)
        geometry_shape = (1,) if profile == "25.03" else (1, 1)
        assert all(detection[name].shape == geometry_shape for name in ("SCALE", "PAD_LEFT", "PAD_TOP"))
        np.testing.assert_allclose(
            [detection[name].flat[0] for name in ("SCALE", "PAD_LEFT", "PAD_TOP")],
            [scale, *padding],
            rtol=1e-6,
            atol=1e-6,
        )
    finally:
        await inference.close()


@pytest.mark.parametrize("half", [False, True])
async def test_server_batches_single_image_requests_without_mixing_results(
    triton_profile: tuple[str, ModelSpec, ModelSpec, ModelSpec, str],
    *,
    half: bool,
) -> None:
    _profile, _detector, _classifier, spec, _metrics_url = triton_profile
    name = "fixture_half" if half else "fixture_nms"
    spec = spec.model_copy(update={"name": name + "_worker"})
    inference = TritonInferenceClient({"test": spec})
    payloads = []
    for i, (height, width) in enumerate(_IMAGE_SHAPES):
        encoded = io.BytesIO()
        Image.new("RGB", (width, height), color=(40 + 30 * i, 100, 200)).save(encoded, format="JPEG")
        payloads.append(encoded.getvalue())
    try:
        # Baseline outputs belong to one image each, including empty NMS outputs.
        expected = [await inference.infer(ModelTarget("test"), payload) for payload in payloads]
        client = inference.clients[spec.endpoint]
        before = await client.get_inference_statistics(model_name=name, as_json=True)
        indices = list(range(len(payloads))) * 8
        actual = await asyncio.gather(*(inference.infer(ModelTarget("test"), payloads[i]) for i in indices))
        for index, result in zip(indices, actual, strict=True):
            assert result.predictions == expected[index].predictions
            assert result.error is None
        after = await client.get_inference_statistics(model_name=name, as_json=True)
        before_count = int(before["model_stats"][0]["inference_count"])
        after_stats = after["model_stats"][0]
        assert int(after_stats["inference_count"]) - before_count == len(indices)
        before_batches = {
            int(row["batch_size"]): int(row["compute_infer"]["count"])
            for row in before["model_stats"][0].get("batch_stats", [])
        }
        assert any(
            int(row["batch_size"]) > 1
            and int(row["compute_infer"]["count"]) > before_batches.get(int(row["batch_size"]), 0)
            for row in after_stats["batch_stats"]
        )
    finally:
        await inference.close()
