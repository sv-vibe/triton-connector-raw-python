"""Portable regressions for worker-compatible repositories and wire consumers."""

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from triton_deploy_tools.export.nms import NmsModelConfig
from triton_deploy_tools.export.worker import build_worker_pipeline
from triton_deploy_tools.inference.client import TritonInferenceClient
from triton_deploy_tools.models import TritonDataType


@pytest.mark.parametrize("profile", ["25.03", "26.09"])
@pytest.mark.parametrize("kind", ["detection", "classification"])
def test_worker_pipeline_has_only_encoded_input(tmp_path: Path, profile: str, kind: str) -> None:
    manifest = build_worker_pipeline(tmp_path, "sample", kind=kind, profile=profile)
    config = (tmp_path / manifest.name / "config.pbtxt").read_text()
    assert 'name: "INPUT_IMAGE"' in config
    assert "TYPE_UINT8" in config
    assert config.count('value: "INPUT_IMAGE"') == 1
    assert manifest.input_name == "INPUT_IMAGE"
    if kind == "detection":
        assert manifest.detection_coordinates == "original_xyxy"
        assert 'name: "OUTPUT_DETECTIONS"' in config
        assert "dims: [ -1, 6 ]" in config
        assert 'value: "scale"' in config
    else:
        assert manifest.output_name == "OUTPUT_CLASSIFICATION"
        assert 'name: "OUTPUT_CLASSIFICATION"' in config
    ast.parse((tmp_path / "sample_worker_preprocess" / "1" / "dali.py").read_text())


def test_dali_client_matches_generated_uint8_contract() -> None:
    grpc = MagicMock()
    with patch("triton_deploy_tools.inference.client.sdk", return_value=grpc):
        client = TritonInferenceClient()
        client.infer_dali("sample", b"encoded")
    grpc.InferInput.assert_called_once_with("INPUT_IMAGE", (1, 7), "UINT8")
    grpc.InferRequestedOutput.assert_called_once_with("OUTPUT_DETECTIONS")
    tensor = grpc.InferInput.return_value.set_data_from_numpy.call_args.args[0]
    np.testing.assert_array_equal(tensor, np.frombuffer(b"encoded", dtype=np.uint8).reshape(1, -1))


def test_harness_reads_messagepack_and_original_binary_name() -> None:
    from triton_connector.api import encode_outcome  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations
    from triton_contracts.events import ModelResult, Outcome, RawMessage  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations
    from triton_deploy_tools.testing.e2e_test import ConnectorE2ETestHarness, E2ETestConfig  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

    outcome = Outcome(
        source=RawMessage("images", "123-0", {b"image_name": b"sample.jpg", b"opaque": b"\xff\x00"}),
        status="completed",
        results=(
            ModelResult(
                "sample",
                "1",
                "detection",
                ({"x1": 1.0, "y1": 2.0, "x2": 3.0, "y2": 4.0, "confidence": 0.9, "class_id": 0},),
                elapsed_ms=2.5,
            ),
        ),
    )
    with patch("redis.Redis.from_url"):
        harness = ConnectorE2ETestHarness(E2ETestConfig(model_name="sample"))
    result = harness._parse_result_message({b"data": encode_outcome(outcome)}, b"456-0")
    assert result.image_path == "sample.jpg"
    assert result.detections[0].x1 == 1.0
    assert result.inference_time_ms == 2.5


def test_harness_pushes_exact_selected_files(tmp_path: Path) -> None:
    from triton_deploy_tools.testing.e2e_test import ConnectorE2ETestHarness, E2ETestConfig  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

    (tmp_path / "a.jpg").write_bytes(b"excluded")
    selected = tmp_path / "z.jpg"
    selected.write_bytes(b"selected")
    with patch("redis.Redis.from_url") as connect:
        connect.return_value.xadd.return_value = b"1-0"
        harness = ConnectorE2ETestHarness(E2ETestConfig())
        harness.push_test_images([selected])
    assert connect.return_value.xadd.call_args.kwargs["fields"]["image_bytes"] == b"selected"


def test_worker_pipeline_cli_selects_profile(tmp_path: Path) -> None:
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
            "--profile",
            "25.03",
            "--kind",
            "classification",
        ],
    ):
        main()
    assert (tmp_path / "sample_worker" / "manifest.json").exists()


def test_generated_worker_repository_passes_structure_validation(tmp_path: Path) -> None:
    from triton_deploy_tools.export.validate import validate_repository  # noqa: PLC0415 - validation entry point.

    build_worker_pipeline(tmp_path, "sample", kind="detection")
    assert all(not errors for errors in validate_repository(tmp_path).values())


@pytest.mark.parametrize("kind", ["detection", "classification"])
def test_fp16_inference_has_explicit_dtype_and_fp32_worker_output(tmp_path: Path, kind: str) -> None:
    manifest = build_worker_pipeline(
        tmp_path,
        "sample",
        kind=kind,
        inference_input_dtype=TritonDataType.TYPE_FP16,
        inference_output_dtype=TritonDataType.TYPE_FP16,
        end2end=True,
    )
    preprocessing = (tmp_path / "sample_worker_preprocess" / "config.pbtxt").read_text()
    script = (tmp_path / "sample_worker_preprocess" / "1" / "dali.py").read_text()
    output = (tmp_path / manifest.name / "config.pbtxt").read_text()
    assert "TYPE_FP16" in preprocessing
    assert "types.FLOAT16" in script
    assert "TYPE_FP32" in output
    if kind == "classification":
        assert "dims: [ 1000 ]" in output


@pytest.mark.parametrize("settings", [{"end2end": True}, {"kind": "classification"}])
def test_explicit_nms_cannot_label_a_pipeline_that_bypasses_it(tmp_path: Path, settings: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="non-end-to-end detection"):
        build_worker_pipeline(tmp_path, "fixture", nms=NmsModelConfig(confidence_threshold=0.001), **settings)
