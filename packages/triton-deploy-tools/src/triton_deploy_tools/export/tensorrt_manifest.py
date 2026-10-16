"""Persist and validate the artifacts supporting a native TensorRT precision claim."""

import hashlib
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from triton_deploy_tools.models import TritonTensorSpec


class ArtifactIdentity(BaseModel):
    """A retained artifact addressed relative to its model directory."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class OptimizationProfile(BaseModel):
    """The single image input profile used by the engine builder."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    minimum: tuple[int, int, int, int]
    optimum: tuple[int, int, int, int]
    maximum: tuple[int, int, int, int]


class TensorRTBuildManifest(BaseModel):
    """Immutable build inputs, actual serving tensors and retained layer evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    precision: Literal["fp32", "fp16"]
    engine: ArtifactIdentity
    source_onnx: ArtifactIdentity
    converted_onnx: ArtifactIdentity
    layer_report: ArtifactIdentity
    original_source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_data: ArtifactIdentity | None = None
    tensorrt_version: str
    modelopt_version: str | None = None
    fp32_nodes: tuple[str, ...] = ()
    keep_io_types: Literal[True] = True
    profile: OptimizationProfile
    input_spec: TritonTensorSpec
    output_spec: TritonTensorSpec
    fp16_compute_layers: tuple[str, ...] = ()


def artifact_identity(model_dir: Path, path: Path) -> ArtifactIdentity:
    """Hash a retained file and refuse files outside the model directory."""
    relative = path.resolve().relative_to(model_dir.resolve())
    return ArtifactIdentity(path=relative.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


class _InspectorTensor(BaseModel):
    """Read the vendor tensor precision while tolerating additional inspector fields."""

    format_dtype: str | None = Field(alias="Format/Datatype", default=None)
    legacy_format_data_type: str | None = Field(alias="Format/DataType", default=None)
    datatype: str | None = Field(alias="Datatype", default=None)
    data_type: str | None = Field(alias="DataType", default=None)
    tensor_format: str | None = Field(alias="Format", default=None)

    def is_fp16(self) -> bool:
        """Require agreeing half dtype claims across old and new inspector schemas."""
        scalar_claims = [value for value in (self.datatype, self.data_type) if value is not None]
        format_claims = [value for value in (self.format_dtype, self.legacy_format_data_type) if value is not None]
        if not scalar_claims and not format_claims:
            return False
        if any(value.strip().casefold() not in _HALF_DTYPES for value in scalar_claims):
            return False
        if any(not _format_is_fp16(value) for value in format_claims):
            return False
        # Format normally has no dtype in TRT11. If one is nevertheless present,
        # it must agree with the separate dtype fields instead of being ignored.
        format_tokens = _dtype_tokens(self.tensor_format or "")
        return not format_tokens or format_tokens <= _HALF_DTYPES


_HALF_DTYPES = frozenset({"half", "fp16", "float16"})
_ARITHMETIC_LAYER_TYPES = frozenset(
    {
        "convolution",
        "caskconvolution",
        "matrixmultiply",
        "fullyconnected",
        "conv_act_pool",
    }
)


def _dtype_tokens(value: str) -> set[str]:
    return set(re.findall(r"\b(?:half|fp\d+|bf\d+|float\d*|bfloat\d+|double|u?int\d*|bool)\b", value.casefold()))


def _format_is_fp16(value: str) -> bool:
    tokens = _dtype_tokens(value)
    return bool(tokens) and tokens <= _HALF_DTYPES


class _InspectorLayer(BaseModel):
    """The fields needed for conservative arithmetic precision evidence."""

    name: str = Field(alias="Name", default="")
    layer_type: str = Field(alias="LayerType", default="")
    tactic_name: str = Field(alias="TacticName", default="")
    inputs: list[_InspectorTensor] = Field(alias="Inputs", default_factory=list[_InspectorTensor])
    outputs: list[_InspectorTensor] = Field(alias="Outputs", default_factory=list[_InspectorTensor])


class _InspectorReport(BaseModel):
    """A typed view of TensorRT's opaque optional inspector JSON boundary."""

    layers: list[_InspectorLayer] = Field(alias="Layers")


def _is_arithmetic_layer(layer: _InspectorLayer) -> bool:
    kind = layer.layer_type.casefold()
    if kind in _ARITHMETIC_LAYER_TYPES:
        return True
    if kind not in {"correlation", "gemm"}:
        return False
    # TRT11 compiler correlation/gemm layers expose their arithmetic via the
    # selected XMMA tactic. Generic kgen kernels cannot qualify by metadata/name.
    operation = "gemm" if kind == "gemm" else "(?:fprop|convolution|gemm)"
    tactic = layer.tactic_name.casefold()
    return (
        re.match(rf"sm\d+_xmma_{operation}_", tactic) is not None
        and re.search(r"_(?:f16f16(?:_|$)|fp16[a-z0-9]*)", tactic) is not None
        and "_f32f32_" not in tactic
    )


def fp16_compute_layers(report: str) -> tuple[str, ...]:
    """Find half arithmetic kernels, excluding casts and reformats.

    Only recognizable convolution and matrix multiplication layers with half
    inputs AND outputs qualify. Half bindings alone do not prove computation.
    """
    evidence = _InspectorReport.model_validate_json(report)
    names: list[str] = []
    for layer in evidence.layers:
        if not _is_arithmetic_layer(layer):
            continue
        tensors = [*layer.inputs, *layer.outputs]
        if layer.inputs and layer.outputs and layer.name and all(tensor.is_fp16() for tensor in tensors):
            names.append(layer.name)
    return tuple(names)


def _validate_profile(manifest: TensorRTBuildManifest) -> None:
    minimum, optimum, maximum = manifest.profile.minimum, manifest.profile.optimum, manifest.profile.maximum
    if minimum[0] != 1 or not 1 <= optimum[0] <= maximum[0]:
        raise ValueError("TensorRT build profile has invalid batch capacity")
    if minimum[1:] != optimum[1:] or minimum[1:] != maximum[1:] or any(dim <= 0 for dim in minimum):
        raise ValueError("TensorRT build profile requires fixed positive image dimensions")
    if tuple(manifest.input_spec.dims[1:]) != minimum[1:]:
        raise ValueError("TensorRT build profile does not match input tensor dimensions")
    if manifest.original_source_sha256 != manifest.source_onnx.sha256:
        raise ValueError("TensorRT original source hash does not match retained source ONNX")


def _validate_artifacts(model_dir: Path, manifest: TensorRTBuildManifest) -> None:
    for identity in (
        manifest.engine,
        manifest.source_onnx,
        manifest.converted_onnx,
        manifest.layer_report,
        manifest.calibration_data,
    ):
        if identity is None:
            continue
        path = model_dir / identity.path
        try:
            observed = artifact_identity(model_dir, path)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Missing or invalid TensorRT build artifact: {identity.path}") from exc
        if observed != identity:
            raise ValueError(f"TensorRT build artifact hash mismatch: {identity.path}")


def _matches_contract(actual: TritonTensorSpec, expected: TritonTensorSpec) -> bool:
    dims = actual.dims
    if dims and dims[0] == -1 and len(expected.dims) == len(dims) - 1:
        dims = dims[1:]
    return actual.name == expected.name and actual.data_type == expected.data_type and dims == expected.dims


def validate_tensorrt_build(
    model_dir: Path,
    *,
    expected_precision: Literal["fp32", "fp16"],
    input_spec: TritonTensorSpec,
    output_spec: TritonTensorSpec,
) -> TensorRTBuildManifest:
    """Reject missing/tampered artifacts, unsupported precision claims and I/O drift."""
    try:
        manifest = TensorRTBuildManifest.model_validate_json((model_dir / "tensorrt-build.json").read_text())
    except (OSError, ValidationError) as exc:
        raise ValueError("Missing or invalid TensorRT build manifest") from exc
    if manifest.precision != expected_precision:
        raise ValueError("TensorRT build precision does not match requested precision")
    if manifest.engine.path != "1/model.plan":
        raise ValueError("TensorRT manifest engine path must be 1/model.plan")
    _validate_artifacts(model_dir, manifest)
    layers = fp16_compute_layers((model_dir / manifest.layer_report.path).read_text())
    if layers != manifest.fp16_compute_layers:
        raise ValueError("TensorRT FP16 computation evidence does not match layer report")
    if expected_precision == "fp16" and (not layers or not manifest.modelopt_version):
        raise ValueError("TensorRT FP16 build requires evidence of FP16 arithmetic computation")
    if not _matches_contract(manifest.input_spec, input_spec) or not _matches_contract(
        manifest.output_spec, output_spec
    ):
        raise ValueError("TensorRT build tensor contract does not match model configuration")
    _validate_profile(manifest)
    return manifest
