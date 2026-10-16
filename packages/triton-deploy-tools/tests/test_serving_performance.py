"""Serving tuning preserves singleton requests and validates server batch capacity."""

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError
from triton_deploy_tools.export.dali import DaliPipelineConfig
from triton_deploy_tools.export.exporter import _export_onnx, _export_tensorrt
from triton_deploy_tools.export.worker import build_worker_pipeline
from triton_deploy_tools.models import TritonDataType, TritonTensorSpec, YoloModelVariant
from triton_deploy_tools.triton_config import DynamicBatchingConfig, TritonModelConfig


@pytest.mark.parametrize("delay", [-1, -1000])
def test_negative_dynamic_queue_delay_rejected(delay: int) -> None:
    with pytest.raises(ValidationError, match="greater than or equal"):
        DynamicBatchingConfig(max_queue_delay_microseconds=delay)


@pytest.mark.parametrize("sizes", [[0], [-1], [1, 1]])
def test_invalid_preferred_batch_sizes_rejected(sizes: list[int]) -> None:
    with pytest.raises(ValidationError, match=r"positive|unique"):
        DynamicBatchingConfig(preferred_batch_size=sizes)


@pytest.mark.parametrize(
    "settings",
    [
        {"max_batch_size": 0},
        {"max_batch_size": 2, "platform": "ensemble", "ensemble_scheduling": []},
        {"max_batch_size": 2, "dynamic_batching": {"preferred_batch_size": [4]}},
    ],
)
def test_invalid_dynamic_scheduler_contract_rejected(settings: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match=r"batch|ensemble"):
        TritonModelConfig.model_validate(
            {"name": "sample", "inputs": [], "outputs": [], "dynamic_batching": {}} | settings
        )


@pytest.mark.parametrize("kind", ["detection", "classification"])
def test_worker_tuning_does_not_batch_encoded_input(tmp_path: Path, kind: str) -> None:
    manifest = build_worker_pipeline(
        tmp_path,
        "sample",
        kind=kind,
        dali_num_threads=8,
        dali_prefetch_queue_depth=1,
        preprocess_instance_count=2,
        nms_instance_count=3,
        rescale_instance_count=4,
        classification_instance_count=5,
    )
    pre = (tmp_path / "sample_worker_preprocess" / "config.pbtxt").read_text()
    ensemble = (tmp_path / manifest.name / "config.pbtxt").read_text()
    assert manifest.max_batch_size == 0
    assert manifest.input_shape == (1, -1)
    assert "max_batch_size: 0" in pre
    assert "dims: [ 1, -1 ]" in pre
    assert "count: 2" in pre
    assert "dynamic_batching" not in pre + ensemble
    tree = ast.parse((tmp_path / "sample_worker_preprocess" / "1" / "dali.py").read_text())
    pipeline = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "pipeline_def"
    )
    assert {kw.arg: ast.literal_eval(kw.value) for kw in pipeline.keywords} == {
        "batch_size": 1,
        "num_threads": 8,
        "device_id": 0,
        "prefetch_queue_depth": 1,
    }
    expected_counts = {"nms": 3, "rescale": 4} if kind == "detection" else {"classification": 5}
    for stage, count in expected_counts.items():
        assert f"count: {count}" in (tmp_path / f"sample_worker_{stage}" / "config.pbtxt").read_text()


@pytest.mark.parametrize("setting", ["num_threads", "prefetch_queue_depth", "instance_count"])
def test_dali_resources_must_be_positive(setting: str) -> None:
    with pytest.raises(ValidationError, match="greater than"):
        DaliPipelineConfig.model_validate({setting: 0})


def test_static_onnx_batch_axis_is_not_advertised_as_dynamic(tmp_path: Path) -> None:
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"model")
    model = MagicMock()
    model.export.return_value = str(artifact)
    tensor = TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[1, 3, 640, 640])
    with (
        patch("triton_deploy_tools.export.exporter.YOLO", return_value=model),
        patch("triton_deploy_tools.export.exporter.inspect_onnx_model", return_value=([tensor], [tensor])),
        pytest.raises(ValueError, match="dynamic batch"),
    ):
        _export_onnx(YoloModelVariant(name="sample", ultralytics_model="sample.pt"), tmp_path / "repo")
    assert not (tmp_path / "repo").exists()


def test_tensorrt_export_capacity_and_queue_settings(tmp_path: Path) -> None:
    artifact = tmp_path / "model.engine"
    artifact.write_bytes(b"model")
    model = MagicMock()
    model.export.return_value = str(artifact)
    with (
        patch("triton_deploy_tools.export.exporter.YOLO", return_value=model),
        patch("triton_deploy_tools.export.exporter.tensorrt_major_version", return_value=10),
        patch("triton_deploy_tools.export.exporter.inspect_tensorrt_model") as inspect,
    ):
        inspect.return_value = (
            b"raw-plan",
            [TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[-1, 3, 640, 640])],
            [TritonTensorSpec(name="output0", data_type=TritonDataType.TYPE_FP32, dims=[-1, 84, -1])],
        )
        directory = _export_tensorrt(
            YoloModelVariant(name="sample", ultralytics_model="sample.pt"),
            tmp_path / "repo",
            half=False,
            max_batch_size=16,
            preferred_batch_size=[],
            max_queue_delay_microseconds=2000,
            instance_count=2,
        )
    assert model.export.call_args.kwargs["batch"] == 16
    assert model.export.call_args.kwargs["dynamic"] is True
    config = (directory / "config.pbtxt").read_text()
    assert "max_batch_size: 16" in config
    assert "max_queue_delay_microseconds: 2000" in config
    assert "preferred_batch_size" not in config
    assert "count: 2" in config
    assert "dims: [ 3, 640, 640 ]" in config
    assert (directory / "1" / "model.plan").read_bytes() == b"raw-plan"


def _engine_sdk(*, max_batch: int, minimum_batch: int = 1) -> MagicMock:
    vendor = MagicMock()
    engine = vendor.Runtime.return_value.deserialize_cuda_engine.return_value
    engine.num_io_tensors = 2
    engine.get_tensor_name.side_effect = ["images", "output0"]
    engine.get_tensor_shape.side_effect = [(-1, 3, -1, -1), (-1, 84, -1)]
    engine.get_tensor_dtype.return_value = "float32"
    vendor.nptype.return_value = "float32"
    engine.get_tensor_mode.side_effect = [vendor.TensorIOMode.INPUT, vendor.TensorIOMode.OUTPUT]
    engine.get_tensor_profile_shape.return_value = [
        (minimum_batch, 3, 32, 32),
        (8, 3, 640, 640),
        (max_batch, 3, 1280, 1280),
    ]
    return vendor


@pytest.mark.parametrize(("minimum", "maximum"), [(1, 4), (2, 16)])
def test_engine_rejects_profile_missing_requested_batch_range(tmp_path: Path, minimum: int, maximum: int) -> None:
    from triton_deploy_tools.export.tensorrt import inspect_tensorrt_model  # noqa: PLC0415 - optional engine boundary.

    artifact = tmp_path / "model.engine"
    artifact.write_bytes(b"raw-plan")
    with (
        patch(
            "triton_deploy_tools.export.tensorrt.sdk",
            return_value=_engine_sdk(max_batch=maximum, minimum_batch=minimum),
        ),
        pytest.raises(ValueError, match=r"profile.*batch"),
    ):
        inspect_tensorrt_model(artifact, max_batch_size=8, image_shape=(3, 640, 640))


def test_engine_metadata_stripped_and_actual_io_types_preserved(tmp_path: Path) -> None:
    from triton_deploy_tools.export.tensorrt import inspect_tensorrt_model  # noqa: PLC0415 - optional engine boundary.

    artifact = tmp_path / "model.engine"
    metadata = b'{"batch": 8}'
    artifact.write_bytes(len(metadata).to_bytes(4, "little") + metadata + b"raw-plan")
    vendor = _engine_sdk(max_batch=8)
    with patch("triton_deploy_tools.export.tensorrt.sdk", return_value=vendor):
        plan, inputs, outputs = inspect_tensorrt_model(artifact, max_batch_size=8, image_shape=(3, 640, 640))
    assert plan == b"raw-plan"
    assert inputs[0].dims == [-1, 3, 640, 640]
    assert inputs[0].data_type == TritonDataType.TYPE_FP32
    assert outputs[0].dims == [-1, 84, -1]
    vendor.Runtime.return_value.deserialize_cuda_engine.assert_called_once_with(b"raw-plan")


def test_cli_worker_tuning_reaches_generated_components(tmp_path: Path) -> None:
    from triton_deploy_tools.__main__ import main  # noqa: PLC0415 - command entry point.

    with patch(
        "sys.argv",
        [
            "triton-deploy-tools",
            "pipeline",
            "--repository-root",
            str(tmp_path),
            "--model",
            "sample",
            "--dali-num-threads",
            "8",
            "--dali-prefetch-queue-depth",
            "1",
            "--preprocess-instance-count",
            "2",
            "--nms-instance-count",
            "3",
            "--rescale-instance-count",
            "4",
        ],
    ):
        main()
    assert "count: 3" in (tmp_path / "sample_worker_nms" / "config.pbtxt").read_text()
    assert "count: 4" in (tmp_path / "sample_worker_rescale" / "config.pbtxt").read_text()


def test_convert_cli_accepts_empty_preferred_sizes_and_queue_delay(tmp_path: Path) -> None:
    from triton_deploy_tools.__main__ import main  # noqa: PLC0415 - command entry point.

    weights = tmp_path / "sample.pt"
    weights.write_bytes(b"weights")
    artifact = tmp_path / "sample.onnx"
    artifact.write_bytes(b"onnx")
    tensor = TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[-1, 3, 640, 640])
    model = MagicMock()
    model.export.return_value = str(artifact)
    with (
        patch(
            "sys.argv",
            [
                "triton-deploy-tools",
                "convert",
                "--weights",
                str(weights),
                "--repository-root",
                str(tmp_path / "repo"),
                "--max-batch-size",
                "4",
                "--preferred-batch-sizes",
                "",
                "--max-queue-delay-microseconds",
                "5000",
                "--instance-count",
                "2",
            ],
        ),
        patch("triton_deploy_tools.export.exporter.YOLO", return_value=model),
        patch("triton_deploy_tools.export.exporter.inspect_onnx_model", return_value=([tensor], [tensor])),
    ):
        main()
    config = (tmp_path / "repo" / "sample" / "config.pbtxt").read_text()
    assert "preferred_batch_size" not in config
    assert "max_batch_size: 4" in config
    assert "max_queue_delay_microseconds: 5000" in config
    assert "count: 2" in config


@pytest.mark.parametrize(
    "settings",
    [
        {"max_batch_size": 0},
        {"max_batch_size": 4, "preferred_batch_size": [8]},
        {"max_queue_delay_microseconds": -1},
        {"instance_count": 0},
        {"enable_dynamic_batching": False, "max_queue_delay_microseconds": 1000},
    ],
)
def test_invalid_serving_settings_fail_before_export(tmp_path: Path, settings: dict[str, object]) -> None:
    model = MagicMock()
    with (
        patch("triton_deploy_tools.export.exporter.YOLO", model),
        pytest.raises(ValueError, match=r"batch|greater|instance|queue"),
    ):
        _export_onnx(YoloModelVariant(name="sample", ultralytics_model="sample.pt"), tmp_path, **settings)
    model.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_default_preferences_fit_lower_batch_capacity(tmp_path: Path) -> None:
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")
    tensor = TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[-1, 3, 640, 640])
    model = MagicMock()
    model.export.return_value = str(artifact)
    with (
        patch("triton_deploy_tools.export.exporter.YOLO", return_value=model),
        patch("triton_deploy_tools.export.exporter.inspect_onnx_model", return_value=([tensor], [tensor])),
    ):
        directory = _export_onnx(
            YoloModelVariant(name="sample", ultralytics_model="sample.pt"), tmp_path / "repo", max_batch_size=2
        )
    assert "preferred_batch_size: [ 1, 2 ]" in (directory / "config.pbtxt").read_text()


@pytest.mark.parametrize(
    "setting",
    [
        "dali_num_threads",
        "dali_prefetch_queue_depth",
        "preprocess_instance_count",
        "nms_instance_count",
        "rescale_instance_count",
        "classification_instance_count",
    ],
)
def test_invalid_worker_resources_fail_without_partial_repository(tmp_path: Path, setting: str) -> None:
    with pytest.raises(ValueError, match=r"positive|greater"):
        build_worker_pipeline(tmp_path, "sample", **{setting: 0})
    assert not list(tmp_path.iterdir())
