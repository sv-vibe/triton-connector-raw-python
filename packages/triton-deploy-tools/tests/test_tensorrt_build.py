"""Native TensorRT export and immutable build evidence contracts."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from triton_deploy_tools.export import tensorrt_build as build_module
from triton_deploy_tools.export.tensorrt_manifest import fp16_compute_layers, validate_tensorrt_build
from triton_deploy_tools.models import TritonDataType, TritonTensorSpec


def _report(layer_type: str = "CaskConvolution", dtype: str = "Half") -> str:
    return json.dumps(
        {
            "Layers": [
                {
                    "Name": "conv",
                    "LayerType": layer_type,
                    "Inputs": [{"Format/Datatype": "Row major linear " + dtype}],
                    "Outputs": [{"Format/Datatype": "Row major linear " + dtype}],
                }
            ]
        }
    )


@pytest.fixture
def vendors() -> dict[str, MagicMock]:
    onnx = MagicMock()
    tensor = SimpleNamespace(type=SimpleNamespace(tensor_type=SimpleNamespace(elem_type=1)))
    onnx.load.return_value.graph.input = [tensor]
    onnx.load.return_value.graph.output = [tensor]
    trt = MagicMock()
    trt.__version__ = "11.3.0.99"
    trt.ILogger = object
    trt.nptype.return_value = np.float32
    trt.Builder.return_value.build_serialized_network.return_value = b"raw-plan"
    network = trt.Builder.return_value.create_network.return_value
    network.num_inputs = 1
    network.get_input.return_value.name = "images"
    network.get_input.return_value.shape = (-1, 3, -1, -1)
    trt.OnnxParser.return_value.parse_from_file.return_value = True
    engine = trt.Runtime.return_value.deserialize_cuda_engine.return_value
    engine.num_io_tensors = 2
    engine.get_tensor_name.side_effect = ["images", "output0"]
    engine.get_tensor_shape.side_effect = [(-1, 3, 640, 640), (-1, 84, 8400)]
    engine.get_tensor_mode.side_effect = [trt.TensorIOMode.INPUT, trt.TensorIOMode.OUTPUT]
    engine.get_tensor_profile_shape.return_value = ((1, 3, 640, 640), (4, 3, 640, 640), (8, 3, 640, 640))
    engine.create_engine_inspector.return_value.get_engine_information.return_value = _report()
    modelopt = MagicMock()
    modelopt.__version__ = "0.46.0"

    def save(_model: object, filename: str) -> None:
        Path(filename).write_bytes(b"mixed")

    onnx.save_model.side_effect = save
    return {"tensorrt": trt, "onnx": onnx, "modelopt": modelopt, "modelopt.onnx.autocast": MagicMock()}


def _build(tmp_path: Path, vendors: dict[str, MagicMock], **options: object) -> object:
    source = tmp_path / "original.onnx"
    source.write_bytes(b"onnx")
    with (
        patch.object(build_module, "sdk", side_effect=lambda name, _extra: vendors[name]),
        patch("triton_deploy_tools.export.tensorrt.sdk", return_value=vendors["tensorrt"]),
    ):
        return build_module.build_tensorrt_from_onnx(source, tmp_path / "model", **options)


def _validate(model_dir: Path, *, precision: str = "fp16", input_name: str = "images") -> object:
    return validate_tensorrt_build(
        model_dir,
        expected_precision=precision,
        input_spec=TritonTensorSpec(name=input_name, data_type=TritonDataType.TYPE_FP32, dims=[3, 640, 640]),
        output_spec=TritonTensorSpec(name="output0", data_type=TritonDataType.TYPE_FP32, dims=[84, 8400]),
    )


def test_native_builder_module_is_optional_sdk_safe() -> None:
    assert callable(build_module.build_tensorrt_from_onnx)
    assert build_module.TensorRTBuildOptions().fp32_nodes == ()


def test_native_fp16_build_records_profile_options_and_validates(tmp_path: Path, vendors: dict[str, MagicMock]) -> None:
    calibration = tmp_path / "calibration.npz"
    calibration.write_bytes(b"calibration")
    options = build_module.TensorRTBuildOptions(calibration_data=calibration, fp32_nodes=("head.*",))
    result = _build(tmp_path, vendors, tensorrt_options=options)
    assert result.input_spec.data_type == TritonDataType.TYPE_FP32
    assert result.output_spec.data_type == TritonDataType.TYPE_FP32
    assert result.profile.maximum == (8, 3, 640, 640)
    assert result.fp16_compute_layers == ("conv",)
    assert (tmp_path / "original.onnx").read_bytes() == b"onnx"
    assert (tmp_path / "model/1/model.plan").read_bytes() == b"raw-plan"
    kwargs = vendors["modelopt.onnx.autocast"].convert_to_mixed_precision.call_args.kwargs
    assert kwargs["keep_io_types"] is True
    assert kwargs["nodes_to_exclude"] == ["head.*"]
    assert kwargs["calibration_data"] == str(calibration)
    builder = vendors["tensorrt"].Builder.return_value
    builder.create_network.assert_called_once_with()
    profile = builder.create_optimization_profile.return_value
    profile.set_shape.assert_called_once_with("images", (1, 3, 640, 640), (4, 3, 640, 640), (8, 3, 640, 640))
    assert builder.create_network.return_value.get_input.return_value.shape == (-1, 3, 640, 640)
    assert _validate(tmp_path / "model") == result


def test_calibration_directory_is_bound_by_inventory_without_copying(
    tmp_path: Path, vendors: dict[str, MagicMock]
) -> None:
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / "a.npz").write_bytes(b"a")
    (calibration / "b.npz").write_bytes(b"b")
    options = build_module.TensorRTBuildOptions(calibration_data=calibration)
    result = _build(tmp_path, vendors, tensorrt_options=options)
    inventory = json.loads((tmp_path / "model" / result.calibration_data.path).read_text())
    assert [file["path"] for file in inventory["files"]] == ["a.npz", "b.npz"]
    assert not list((tmp_path / "model").rglob("*.npz"))
    assert _validate(tmp_path / "model") == result


@pytest.mark.parametrize(
    "artifact", ["1/model.plan", "source.onnx", "converted.onnx", "tensorrt-layers.json", "calibration-data.json"]
)
def test_manifest_rejects_tampered_artifact(tmp_path: Path, vendors: dict[str, MagicMock], artifact: str) -> None:
    calibration = tmp_path / "calibration.npz"
    calibration.write_bytes(b"calibration")
    _build(tmp_path, vendors, tensorrt_options=build_module.TensorRTBuildOptions(calibration_data=calibration))
    (tmp_path / "model" / artifact).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash"):
        _validate(tmp_path / "model")


def test_missing_manifest_is_invalid_build_evidence(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="build manifest"):
        _validate(tmp_path)


@pytest.mark.parametrize(
    ("precision", "input_name", "error"), [("fp32", "images", "precision"), ("fp16", "other", "tensor contract")]
)
def test_manifest_rejects_contract_mismatch(
    tmp_path: Path, vendors: dict[str, MagicMock], precision: str, input_name: str, error: str
) -> None:
    _build(tmp_path, vendors)
    with pytest.raises(ValueError, match=error):
        _validate(tmp_path / "model", precision=precision, input_name=input_name)


@pytest.mark.parametrize("layer_type", ["Reformat", "Cast", "Shuffle", "Constant", "PointWise"])
def test_cast_only_layer_report_cannot_qualify_as_fp16(layer_type: str) -> None:
    assert fp16_compute_layers(_report(layer_type)) == ()


def test_pure_fp32_engine_cannot_qualify_as_fp16(tmp_path: Path, vendors: dict[str, MagicMock]) -> None:
    engine = vendors["tensorrt"].Runtime.return_value.deserialize_cuda_engine.return_value
    engine.create_engine_inspector.return_value.get_engine_information.return_value = _report(dtype="Float")
    with pytest.raises(ValueError, match="FP16 arithmetic"):
        _build(tmp_path, vendors)


def test_fp32_native_build_does_not_load_modelopt(tmp_path: Path, vendors: dict[str, MagicMock]) -> None:
    vendors.pop("modelopt")
    vendors.pop("modelopt.onnx.autocast")
    result = _build(tmp_path, vendors, half=False)
    assert result.precision == "fp32"
    assert _validate(tmp_path / "model", precision="fp32") == result


def test_builder_failure_retains_native_diagnostics(tmp_path: Path, vendors: dict[str, MagicMock]) -> None:
    trt = vendors["tensorrt"]
    trt.Builder.return_value.build_serialized_network.return_value = None

    def builder(diagnostics: object) -> MagicMock:
        diagnostics.log("ERROR", "insufficient device memory")
        return trt.Builder.return_value

    trt.Builder.side_effect = builder
    with pytest.raises(ValueError, match="insufficient device memory"):
        _build(tmp_path, vendors)


def test_parser_failure_retains_native_diagnostics(tmp_path: Path, vendors: dict[str, MagicMock]) -> None:
    parser = vendors["tensorrt"].OnnxParser.return_value
    parser.parse_from_file.return_value = False
    parser.num_errors = 1
    parser.get_error.return_value = "unsupported operator"
    with pytest.raises(ValueError, match="unsupported operator"):
        _build(tmp_path, vendors)


@pytest.mark.parametrize("shape", [(8, 3, 640, 640), (-1, 3, 512, 512)])
def test_builder_rejects_incompatible_source_capacity(
    tmp_path: Path, vendors: dict[str, MagicMock], shape: tuple[int, ...]
) -> None:
    vendors["tensorrt"].Builder.return_value.create_network.return_value.get_input.return_value.shape = shape
    with pytest.raises(ValueError, match="input"):
        _build(tmp_path, vendors)


@pytest.mark.parametrize("field", ["original_source_sha256", "fp16_compute_layers", "engine"])
def test_manifest_rejects_inconsistent_build_claims(tmp_path: Path, vendors: dict[str, MagicMock], field: str) -> None:
    _build(tmp_path, vendors)
    path = tmp_path / "model/tensorrt-build.json"
    data = json.loads(path.read_text())
    changes = {
        "original_source_sha256": "0" * 64,
        "fp16_compute_layers": [],
        "engine": {"path": "source.onnx", "sha256": data["source_onnx"]["sha256"]},
    }
    data[field] = changes[field]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="TensorRT"):
        _validate(tmp_path / "model")


def test_source_cannot_be_overwritten_when_it_is_the_converted_destination(
    tmp_path: Path, vendors: dict[str, MagicMock]
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    source = model_dir / "converted.onnx"
    source.write_bytes(b"original")
    with (
        patch.object(build_module, "sdk", side_effect=lambda name, _extra: vendors[name]),
        pytest.raises(ValueError, match="overwrite"),
    ):
        build_module.build_tensorrt_from_onnx(source, model_dir)
    assert source.read_bytes() == b"original"


def test_inspector_retains_runtime_until_engine_inspection_finishes(
    tmp_path: Path, vendors: dict[str, MagicMock]
) -> None:
    engine = vendors["tensorrt"].Runtime.return_value.deserialize_cuda_engine.return_value
    runtime_alive = []

    class Runtime:
        def __init__(self, _diagnostics: object) -> None:
            runtime_alive.append(True)

        def deserialize_cuda_engine(self, _plan: bytes) -> MagicMock:
            return engine

        def __del__(self) -> None:
            runtime_alive.pop()

    def report(_format: object) -> str:
        if not runtime_alive:
            raise RuntimeError("TensorRT runtime destroyed before engine inspection")
        return _report()

    vendors["tensorrt"].Runtime.side_effect = Runtime
    engine.create_engine_inspector.return_value.get_engine_information.side_effect = report
    _build(tmp_path, vendors)


@pytest.mark.parametrize("dtype_field", ["Datatype", "DataType"])
@pytest.mark.parametrize("layer_type", ["conv_act_pool", "CaskConvolution", "MatrixMultiply"])
def test_tensorrt11_documented_tensor_dtype_schema_proves_arithmetic(dtype_field: str, layer_type: str) -> None:
    # NVIDIA's TRT11 migration page uses Datatype in JSON and DataType in prose.
    report = {
        "Layers": [
            {
                "Name": "fused_conv",
                "LayerType": layer_type,
                "Inputs": [{dtype_field: "Half", "Format": "(Linear) Row major linear format"}],
                "Outputs": [{dtype_field: "Half", "Format": "(Linear) Row major linear format"}],
            }
        ],
        "I/O Tensors": [{"Name": "images", "DataType": "Float"}],
    }
    assert fp16_compute_layers(json.dumps(report)) == ("fused_conv",)


def test_legacy_migration_documentation_format_dtype_spelling_is_supported() -> None:
    report = {
        "Layers": [
            {
                "Name": "conv",
                "LayerType": "Convolution",
                "Inputs": [{"Format/DataType": "Row major linear FP16"}],
                "Outputs": [{"Format/DataType": "Row major linear FP16"}],
            }
        ]
    }
    assert fp16_compute_layers(json.dumps(report)) == ("conv",)


@pytest.mark.parametrize("dtype", ["Float", "Int8", "BFloat16", "", "unknown"])
def test_tensorrt11_nonhalf_or_unknown_dtype_never_proves_fp16(dtype: str) -> None:
    report = {
        "Layers": [
            {
                "Name": "conv",
                "LayerType": "conv_act_pool",
                "Inputs": [{"Datatype": dtype}],
                "Outputs": [{"Datatype": dtype}],
            }
        ]
    }
    assert fp16_compute_layers(json.dumps(report)) == ()


@pytest.mark.parametrize(
    "claims",
    [
        {"Datatype": "Float", "Format/Datatype": "Row major linear Half"},
        {"Datatype": "Half", "DataType": "Float"},
        {"DataType": "Half", "Format/DataType": "Row major linear FP32"},
        {"Format/Datatype": "Half", "Format/DataType": "FP32"},
        {"Datatype": "Half", "Format": "Row major linear FP32"},
        {"Format/Datatype": "Row major linear Half Float"},
    ],
)
def test_conflicting_dtype_claims_never_prove_fp16(claims: dict[str, str]) -> None:
    report = {
        "Layers": [
            {
                "Name": "conv",
                "LayerType": "CaskConvolution",
                "Inputs": [claims],
                "Outputs": [claims],
            }
        ]
    }
    assert fp16_compute_layers(json.dumps(report)) == ()


@pytest.mark.parametrize(
    "layer_type",
    ["Cast", "cast", "Reformat", "reformat", "ForeignNode", "PointWise", "Shuffle", "Constant", "ConvolutionReformat"],
)
def test_tensorrt11_requires_recognizable_arithmetic_layer_type(layer_type: str) -> None:
    report = {
        "Layers": [
            {
                "Name": "conv_name_cannot_prove_compute",
                "LayerType": layer_type,
                "TacticName": "fp16_convolution_kernel",
                "Inputs": [{"Datatype": "Half"}],
                "Outputs": [{"Datatype": "Half"}],
            }
        ]
    }
    assert fp16_compute_layers(json.dumps(report)) == ()


def test_actual_tensorrt11_report_proves_convolution_and_gemm_without_counting_kgen() -> None:
    report = Path(__file__).parent / "fixtures/tensorrt11-layer-report.json"
    assert fp16_compute_layers(report.read_text()) == (
        "/model.0/conv/Conv_myl0_2",
        "/model.10/m/m.0/attn/MatMul_myl0_80",
    )


@pytest.mark.parametrize("kind", ["correlation", "gemm"])
@pytest.mark.parametrize("tactic", ["", "cast_fp16", "sm80_xmma_gemm_f32f32_f32f32_f32"])
def test_compiler_arithmetic_requires_a_matching_fp16_kernel_tactic(kind: str, tactic: str) -> None:
    report = {
        "Layers": [
            {
                "Name": "arithmetic",
                "LayerType": kind,
                "TacticName": tactic,
                "Inputs": [{"Datatype": "Half"}],
                "Outputs": [{"Datatype": "Half"}],
            }
        ]
    }
    assert fp16_compute_layers(json.dumps(report)) == ()


def test_half_only_kgen_with_convolution_metadata_is_not_arithmetic_evidence() -> None:
    report = {
        "Layers": [
            {
                "Name": "generated",
                "LayerType": "kgen",
                "TacticName": "sm80_xmma_fprop_implicit_gemm_f16f16_f16f16_f16",
                "Metadata": "[ONNX Layer: Conv]",
                "Inputs": [{"Datatype": "Half"}],
                "Outputs": [{"Datatype": "Half"}],
            }
        ]
    }
    assert fp16_compute_layers(json.dumps(report)) == ()
