"""Native TensorRT precision is verified independently of its tensor interface."""

import json
from pathlib import Path

import pytest
from triton_deploy_tools.benchmarks.tuning import PerformanceCandidate
from triton_deploy_tools.export.tensorrt_manifest import (
    OptimizationProfile,
    TensorRTBuildManifest,
    artifact_identity,
)
from triton_deploy_tools.models import TritonDataType, TritonTensorSpec

from scripts.benchmark_reference import ReferenceConfig, prepare_repository


def _tensor_reference(tmp_path: Path, *, dtype: str = "TYPE_FP32") -> ReferenceConfig:
    model = tmp_path / "source" / "candidate"
    (model / "1").mkdir(parents=True)
    (model / "1" / "model.plan").write_bytes(b"test-plan")
    (model / "config.pbtxt").write_text(
        'name: "candidate"\nplatform: "tensorrt_plan"\nmax_batch_size: 8\n'
        f'input [{{name: "images" data_type: {dtype} dims: [3,640,640]}}]\n'
        f'output [{{name: "output0" data_type: {dtype} dims: [84,8400]}}]\n'
        "instance_group [{kind: KIND_GPU count: 1}]\n",
    )
    return ReferenceConfig(
        repository=tmp_path / "source",
        image_dir=tmp_path / "images",
        checkpoint=tmp_path / "model.pt",
        fp16_model="candidate",
    )


@pytest.mark.parametrize("dtype", ["TYPE_FP32", "TYPE_FP16"])
def test_tensorrt_precision_requires_build_evidence(tmp_path: Path, dtype: str) -> None:
    config = _tensor_reference(tmp_path, dtype=dtype)
    with pytest.raises(ValueError, match=r"[Mm]anifest|build evidence|build manifest"):
        prepare_repository(tmp_path / "owned", config, PerformanceCandidate(precision="fp16"))


def test_tensorrt_wrong_dtype_is_rejected_before_serving(tmp_path: Path) -> None:
    config = _tensor_reference(tmp_path, dtype="TYPE_INT8")
    with pytest.raises(ValueError, match=r"dtype|FP16|FP32|precision"):
        prepare_repository(tmp_path / "owned", config, PerformanceCandidate(precision="fp16"))


def _build_evidence(config: ReferenceConfig) -> None:
    model = config.repository / config.fp16_model
    source = model / "source.onnx"
    source.write_bytes(b"source-graph")
    converted = model / "converted.onnx"
    converted.write_bytes(b"mixed-graph")
    layers = model / "tensorrt-layers.json"
    layers.write_text(
        json.dumps(
            {
                "Layers": [
                    {
                        "Name": "conv",
                        "LayerType": "CaskConvolution",
                        "Inputs": [{"Format/Datatype": "Half"}],
                        "Outputs": [{"Format/Datatype": "Half"}],
                    },
                ],
            },
        ),
    )
    manifest = TensorRTBuildManifest(
        precision="fp16",
        engine=artifact_identity(model, model / "1/model.plan"),
        source_onnx=artifact_identity(model, source),
        converted_onnx=artifact_identity(model, converted),
        layer_report=artifact_identity(model, layers),
        original_source_sha256=artifact_identity(model, source).sha256,
        tensorrt_version="11.3.0.99",
        modelopt_version="0.46.0",
        profile=OptimizationProfile(
            minimum=(1, 3, 640, 640),
            optimum=(4, 3, 640, 640),
            maximum=(8, 3, 640, 640),
        ),
        input_spec=TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[-1, 3, 640, 640]),
        output_spec=TritonTensorSpec(name="output0", data_type=TritonDataType.TYPE_FP32, dims=[-1, 84, 8400]),
        fp16_compute_layers=("conv",),
    )
    (model / "tensorrt-build.json").write_text(manifest.model_dump_json())


def test_manifest_backed_mixed_precision_preserves_fp32_io(tmp_path: Path) -> None:
    config = _tensor_reference(tmp_path)
    _build_evidence(config)
    source = config.repository / config.fp16_model
    before = {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    owned = tmp_path / "owned"
    spec = prepare_repository(owned, config, PerformanceCandidate(precision="fp16"))
    assert spec.max_batch_size == 0
    for stage in ("preprocess", "nms", "rescale"):
        text = (owned / f"candidate_worker_{stage}" / "config.pbtxt").read_text()
        assert "TYPE_FP16" not in text
    assert (owned / "candidate" / "tensorrt-build.json").read_bytes() == before[Path("tensorrt-build.json")]
    assert {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("artifact", ["1/model.plan", "converted.onnx", "tensorrt-layers.json"])
def test_runner_rejects_tampered_build_evidence(tmp_path: Path, artifact: str) -> None:
    config = _tensor_reference(tmp_path)
    _build_evidence(config)
    (config.repository / config.fp16_model / artifact).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        prepare_repository(tmp_path / "owned", config, PerformanceCandidate(precision="fp16"))


def test_runner_rejects_batch_capacity_claim_above_engine_profile(tmp_path: Path) -> None:
    config = _tensor_reference(tmp_path)
    _build_evidence(config)
    path = config.repository / config.fp16_model / "config.pbtxt"
    path.write_text(path.read_text().replace("max_batch_size: 8", "max_batch_size: 16"))
    with pytest.raises(ValueError, match="engine profile capacity"):
        prepare_repository(tmp_path / "owned", config, PerformanceCandidate(precision="fp16", triton_max_batch_size=16))
