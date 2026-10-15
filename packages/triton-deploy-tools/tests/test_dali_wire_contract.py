"""Portable code-generation checks using DALI's observed nearest-integer cast semantics."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from triton_deploy_tools.export.dali import DaliPipelineConfig, build_dali_model_config, generate_dali_pipeline_script
from triton_deploy_tools.export.worker import build_worker_pipeline
from triton_deploy_tools.inference.client import TritonInferenceClient


def _execute_sample(script: str, height: int, width: int, size: tuple[int, int]) -> tuple[Any, dict[str, Any]]:
    observations: dict[str, Any] = {"slices": []}

    def cast(value: Any, *, dtype: Any) -> Any:  # noqa: ANN401 - simulated DALI cast boundary.
        data = np.asarray(value)
        return np.rint(data).astype(dtype) if dtype == np.int32 else data.astype(dtype)

    def decode(_value: Any, *, affine: bool = True, **_kwargs: Any) -> None:  # noqa: ANN401 - simulated decoder boundary.
        observations["affine"] = affine

    def resize(_value: Any, *, resize_x: Any, resize_y: Any, **_kwargs: Any) -> None:  # noqa: ANN401 - simulated resize boundary.
        observations["antialias"] = _kwargs.get("antialias", True)
        observations["resize"] = (np.asarray(resize_y), np.asarray(resize_x))

    def slice_tensor(data: Any, anchor: Any, shape: Any, **_kwargs: Any) -> Any:  # noqa: ANN401 - simulated slice boundary.
        if isinstance(data, np.ndarray):
            return data[int(anchor) : int(anchor) + int(shape)]
        observations["slices"].append((np.asarray(anchor), np.asarray(shape)))
        return None

    def minimum(values: Any) -> Any:  # noqa: ANN401 - simulated DALI reduction boundary.
        if np.asarray(values).dtype == np.float64:
            raise TypeError("Unsupported input type: double")
        return np.min(values)

    fn = SimpleNamespace(
        external_source=lambda **_: None,
        decoders=SimpleNamespace(image=decode),
        peek_image_shape=lambda _: np.array([height, width, 3], dtype=np.int32),
        slice=slice_tensor,
        cast=cast,
        resize=resize,
        cat=lambda *values, **kwargs: np.concatenate(values, axis=kwargs.get("axis", 0)),
        reductions=SimpleNamespace(min=minimum),
        color_space_conversion=lambda *_args, **_kwargs: None,
        crop_mirror_normalize=lambda *_args, **kwargs: np.zeros((3, *size), dtype=kwargs["dtype"]),
        expand_dims=lambda data, *, axes: np.expand_dims(data, axis=tuple(axes)),
    )
    namespace = {
        "fn": fn,
        "dmath": SimpleNamespace(min=np.minimum, max=np.maximum, floor=np.floor),
        "types": SimpleNamespace(
            FLOAT=np.float32,
            FLOAT16=np.float16,
            FLOAT64=np.float64,
            INT32=np.int32,
            BGR="BGR",
            RGB="RGB",
            INTERP_LINEAR="linear",
        ),
        "autoserialize": lambda function: function,
        "pipeline_def": lambda **_: lambda function: function,
    }
    tree = ast.parse(script)
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, "generated-dali-contract", "exec"), namespace)  # noqa: S102 - execute our generated math with an SDK fixture.
    return namespace["pipe"](), observations


@pytest.mark.parametrize("kind", ["detection", "classification"])
@pytest.mark.parametrize(
    ("height", "width"),
    [(321, 517), (911, 203), (137, 1001), (479, 641), (909, 2304), (2304, 909), (45, 2304), (2304, 45)],
)
def test_generated_math_matches_integer_geometry_and_single_dali_batch(
    tmp_path: Path, kind: str, height: int, width: int
) -> None:
    manifest = build_worker_pipeline(tmp_path, "sample", kind=kind)
    script = (tmp_path / "sample_worker_preprocess" / "1" / "dali.py").read_text()
    output, observed = _execute_sample(script, height, width, (224, 224) if kind == "classification" else (640, 640))
    tensor = output if kind == "classification" else output[0]
    expected_shape = (3, 224, 224) if kind == "classification" else (3, 640, 640)
    assert tensor.shape == expected_shape
    assert manifest.input_shape == (1, -1)
    assert observed["affine"] is False
    assert observed["antialias"] is False
    new_h, new_w = observed["resize"]
    assert new_h.dtype == np.float32
    assert new_w.dtype == np.float32
    if kind == "classification":
        expected_h = int(height * 256 / min(height, width))
        expected_w = int(width * 256 / min(height, width))
        assert float(new_h[0]) == expected_h
        assert float(new_w[0]) == expected_w
        np.testing.assert_array_equal(observed["slices"][0][0], [(expected_h - 224) // 2, (expected_w - 224) // 2])
    else:
        scale = min(640 / height, 640 / width)
        assert float(new_h[0]) == round(height * scale)
        assert float(new_w[0]) == round(width * scale)
        assert output[1].dtype == np.float32
        pad_top = (640 - round(height * scale)) // 2
        pad_left = (640 - round(width * scale)) // 2
        np.testing.assert_array_equal(observed["slices"][0][0], [-pad_top, -pad_left])
        assert float(output[2][0]) == pad_left
        assert float(output[3][0]) == pad_top


def test_legacy_generator_declares_singleton_encoded_wire_axis() -> None:
    config = build_dali_model_config("sample", DaliPipelineConfig())
    assert config.inputs[0].dims == [1, -1]
    assert config.outputs[0].dims == [1, 3, 640, 640]


def test_tool_client_uses_singleton_encoded_wire_axis() -> None:
    grpc = MagicMock()
    with patch("triton_deploy_tools.inference.client.sdk", return_value=grpc):
        TritonInferenceClient().infer_dali("sample", b"encoded")
    grpc.InferInput.assert_called_once_with("INPUT_IMAGE", (1, 7), "UINT8")


@pytest.mark.parametrize("kind", ["detection", "classification"])
def test_decoder_cpu_affinity_is_explicitly_configurable(tmp_path: Path, kind: str) -> None:
    build_worker_pipeline(tmp_path, "sample", kind=kind, decoder_affine=True)
    script = (tmp_path / "sample_worker_preprocess" / "1" / "dali.py").read_text()
    _, observed = _execute_sample(script, 640, 640, (224, 224) if kind == "classification" else (640, 640))
    assert observed["affine"] is True
    legacy = generate_dali_pipeline_script(DaliPipelineConfig(decoder_affine=True))
    _, observed = _execute_sample(legacy, 640, 640, (640, 640))
    assert observed["affine"] is True


@pytest.mark.parametrize(("profile", "dims"), [("25.03", "[ 1 ]"), ("26.09", "[ 1, 1 ]")])
def test_native_geometry_matches_profile_backend_rank(tmp_path: Path, profile: str, dims: str) -> None:
    build_worker_pipeline(tmp_path, "sample", profile=profile)
    # The backend versions expose scalar geometry with different physical ranks.
    for model in ["sample_worker_preprocess", "sample_worker_rescale"]:
        text = (tmp_path / model / "config.pbtxt").read_text()
        for name in ["SCALE", "PAD_LEFT", "PAD_TOP"]:
            start = text.index(f'name: "{name}"')
            assert f"dims: {dims}" in text[start : start + 100]


@pytest.mark.parametrize(("height", "width"), [(129, 66113), (66113, 129)])
def test_classification_shape_math_preserves_floor_near_float32_boundary(
    tmp_path: Path, height: int, width: int
) -> None:
    # This uses only shape metadata; it allocates no large source or resized image.
    build_worker_pipeline(tmp_path, "sample", kind="classification")
    script = (tmp_path / "sample_worker_preprocess" / "1" / "dali.py").read_text()
    _, observed = _execute_sample(script, height, width, (224, 224))
    resized_h, resized_w = observed["resize"]
    assert float(resized_h[0]) == int(height * 256 / min(height, width))
    assert float(resized_w[0]) == int(width * 256 / min(height, width))
