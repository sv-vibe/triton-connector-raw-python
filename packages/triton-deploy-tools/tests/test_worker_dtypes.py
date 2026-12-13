"""Inference I/O precision stays independent across generated worker stages."""

import ast
import re
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pytest
from triton_deploy_tools.export.worker import build_worker_pipeline
from triton_deploy_tools.models import TritonDataType

_FLOAT_DTYPES = [TritonDataType.TYPE_FP16, TritonDataType.TYPE_FP32]


def _tensor_dtype(root: Path, stage: str, tensor: str) -> str:
    config = (root / f"sample_worker{stage}" / "config.pbtxt").read_text()
    match = re.search(rf'name: "{tensor}"\s+data_type: (TYPE_\w+)', config)
    assert match is not None, config
    return match[1]


def _normalization_dtype(root: Path) -> str:
    tree = ast.parse((root / "sample_worker_preprocess" / "1" / "dali.py").read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "crop_mirror_normalize"
        ):
            for keyword in node.keywords:
                if keyword.arg == "dtype" and isinstance(keyword.value, ast.Attribute):
                    return keyword.value.attr
    pytest.fail("Generated DALI normalization has no dtype")


@pytest.mark.parametrize(("kind", "end2end"), [("detection", False), ("detection", True), ("classification", False)])
@pytest.mark.parametrize("input_dtype", _FLOAT_DTYPES)
@pytest.mark.parametrize("output_dtype", _FLOAT_DTYPES)
def test_worker_uses_each_inference_dtype_independently(
    tmp_path: Path,
    kind: Literal["detection", "classification"],
    *,
    end2end: bool,
    input_dtype: TritonDataType,
    output_dtype: TritonDataType,
) -> None:
    build_worker_pipeline(
        tmp_path,
        "sample",
        kind=kind,
        end2end=end2end,
        inference_input_dtype=input_dtype,
        inference_output_dtype=output_dtype,
    )
    assert _tensor_dtype(tmp_path, "_preprocess", "OUTPUT_0") == input_dtype.value
    assert _normalization_dtype(tmp_path) == ("FLOAT16" if input_dtype == TritonDataType.TYPE_FP16 else "FLOAT")
    if kind == "classification":
        assert _tensor_dtype(tmp_path, "_classification", "INPUT_LOGITS") == output_dtype.value
        assert _tensor_dtype(tmp_path, "_classification", "OUTPUT_CLASSIFICATION") == "TYPE_FP32"
        assert _tensor_dtype(tmp_path, "", "OUTPUT_CLASSIFICATION") == "TYPE_FP32"
    else:
        if not end2end:
            assert _tensor_dtype(tmp_path, "_nms", "INPUT_0") == output_dtype.value
            assert _tensor_dtype(tmp_path, "_nms", "OUTPUT_0") == "TYPE_FP32"
        assert _tensor_dtype(tmp_path, "_rescale", "DETECTIONS") == (output_dtype.value if end2end else "TYPE_FP32")
        for geometry in ("SCALE", "PAD_LEFT", "PAD_TOP"):
            assert _tensor_dtype(tmp_path, "_preprocess", geometry) == "TYPE_FP32"
            assert _tensor_dtype(tmp_path, "_rescale", geometry) == "TYPE_FP32"
        assert _tensor_dtype(tmp_path, "_rescale", "RESCALED_DETECTIONS") == "TYPE_FP32"
        assert _tensor_dtype(tmp_path, "", "OUTPUT_DETECTIONS") == "TYPE_FP32"


@pytest.mark.parametrize("explicit", ["input", "output", "neither"])
def test_unspecified_dtype_defaults_to_fp32(tmp_path: Path, explicit: str) -> None:
    if explicit == "input":
        build_worker_pipeline(tmp_path, "sample", inference_input_dtype=TritonDataType.TYPE_FP16)
    elif explicit == "output":
        build_worker_pipeline(tmp_path, "sample", inference_output_dtype=TritonDataType.TYPE_FP16)
    else:
        build_worker_pipeline(tmp_path, "sample")
    assert _tensor_dtype(tmp_path, "_preprocess", "OUTPUT_0") == ("TYPE_FP16" if explicit == "input" else "TYPE_FP32")
    assert _tensor_dtype(tmp_path, "_nms", "INPUT_0") == ("TYPE_FP16" if explicit == "output" else "TYPE_FP32")


@pytest.mark.parametrize("argument", ["inference_input_dtype", "inference_output_dtype"])
@pytest.mark.parametrize(
    "unsupported", [TritonDataType.TYPE_INT32, TritonDataType.TYPE_UINT8, TritonDataType.TYPE_INT64]
)
def test_unsupported_inference_dtype_does_not_write_repository(
    tmp_path: Path, argument: str, unsupported: TritonDataType
) -> None:
    repository = tmp_path / "repository"
    with pytest.raises(ValueError, match="FP16 or FP32"):
        build_worker_pipeline(repository, "sample", **{argument: unsupported})
    assert not repository.exists()


@pytest.mark.parametrize(("input_dtype", "output_dtype"), [("fp16", "fp32"), ("fp32", "fp16")])
def test_cli_sets_independent_inference_dtypes(tmp_path: Path, input_dtype: str, output_dtype: str) -> None:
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
            "--inference-input-dtype",
            input_dtype,
            "--inference-output-dtype",
            output_dtype,
        ],
    ):
        main()
    assert _tensor_dtype(tmp_path, "_preprocess", "OUTPUT_0") == f"TYPE_{input_dtype.upper()}"
    assert _tensor_dtype(tmp_path, "_nms", "INPUT_0") == f"TYPE_{output_dtype.upper()}"


def test_planning_defers_file_access_until_materialization(tmp_path: Path) -> None:
    from triton_deploy_tools.export.worker import plan_worker_pipeline, write_worker_pipeline  # noqa: PLC0415

    with (
        patch.object(Path, "read_text", side_effect=AssertionError),
        patch.object(Path, "mkdir", side_effect=AssertionError),
    ):
        plan = plan_worker_pipeline("sample", inference_output_dtype=TritonDataType.TYPE_FP16)
    assert plan.manifest.name == "sample_worker"
    assert plan.preprocessing.outputs[0].data_type == TritonDataType.TYPE_FP32
    assert write_worker_pipeline(tmp_path, plan) == plan.manifest
    assert _tensor_dtype(tmp_path, "_nms", "INPUT_0") == "TYPE_FP16"


def test_pipeline_rejects_removed_half_switch(tmp_path: Path) -> None:
    from triton_deploy_tools.__main__ import main  # noqa: PLC0415

    with (
        patch(
            "sys.argv",
            ["triton-deploy-tools", "pipeline", "--repository-root", str(tmp_path), "--model", "a", "--half"],
        ),
        pytest.raises(SystemExit) as exc,
    ):
        main()
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())
