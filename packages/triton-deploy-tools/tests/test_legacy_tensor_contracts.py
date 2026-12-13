"""Every preserved conversion ensemble edge must agree in physical rank and dtype."""

from pathlib import Path

import pytest
from google.protobuf import text_format
from triton_deploy_tools.cli.convert import _generate_postprocess_models
from triton_deploy_tools.models import TritonDataType, TritonModelConfig, TritonTensorSpec
from tritonclient.grpc import model_config_pb2


def _physical_tensor(
    config: model_config_pb2.ModelConfig,
    tensor: model_config_pb2.ModelInput | model_config_pb2.ModelOutput,
) -> tuple[int, list[int]]:
    dims = list(tensor.dims)
    return tensor.data_type, ([1, *dims] if config.max_batch_size else dims)


def _assert_compatible(first: tuple[int, list[int]], second: tuple[int, list[int]]) -> None:
    assert first[0] == second[0], "Mapped tensor dtypes differ"
    assert len(first[1]) == len(second[1]), "Mapped tensor ranks differ"
    assert all(left == right or -1 in (left, right) for left, right in zip(first[1], second[1], strict=True))


@pytest.mark.parametrize("dtype", [TritonDataType.TYPE_FP32, TritonDataType.TYPE_FP16])
@pytest.mark.parametrize("max_batch_size", [0, 8])
@pytest.mark.parametrize(
    ("nms", "rescale", "end2end"),
    [(False, False, False), (True, False, False), (False, True, True), (True, True, False)],
)
def test_convert_generated_edges_match(  # noqa: PLR0913 - tensor-graph parameter matrix.
    *, dtype: TritonDataType, max_batch_size: int, nms: bool, rescale: bool, end2end: bool, tmp_path: Path
) -> None:
    model_dir = tmp_path / "detector"
    model_dir.mkdir()
    input_dims = [3, 640, 640]
    output_dims = [-1, 6] if end2end else [84, 8400]
    if not max_batch_size:
        input_dims = [1, *input_dims]
        output_dims = [1, *output_dims]
    config = TritonModelConfig(
        name="detector",
        platform="onnxruntime_onnx",
        max_batch_size=max_batch_size,
        inputs=[TritonTensorSpec(name="images", data_type=dtype, dims=input_dims)],
        outputs=[TritonTensorSpec(name="output0", data_type=dtype, dims=output_dims)],
    )
    (model_dir / "config.pbtxt").write_text(config.to_pbtxt())
    _generate_postprocess_models(
        tmp_path,
        [model_dir],
        generate_nms=nms,
        generate_rescale=rescale,
        generate_dali=True,
        end2end=end2end,
        target_size=(640, 640),
    )
    configs = {}
    for path in tmp_path.glob("*/config.pbtxt"):
        parsed = model_config_pb2.ModelConfig()
        text_format.Parse(path.read_text(), parsed)
        configs[parsed.name] = parsed
    ensemble = next(value for value in configs.values() if value.platform == "ensemble")
    if rescale:
        assert [tensor.name for tensor in ensemble.input] == ["INPUT_IMAGE"]
        assert (tmp_path / "detector_worker" / "manifest.json").exists()
    wires = {tensor.name: _physical_tensor(ensemble, tensor) for tensor in ensemble.input}
    wires.update({tensor.name: _physical_tensor(ensemble, tensor) for tensor in ensemble.output})
    for step in ensemble.ensemble_scheduling.step:
        model = configs[step.model_name]
        for tensor in model.input:
            _assert_compatible(wires[step.input_map[tensor.name]], _physical_tensor(model, tensor))
        for tensor in model.output:
            mapped = step.output_map[tensor.name]
            actual = _physical_tensor(model, tensor)
            if mapped in wires:
                _assert_compatible(wires[mapped], actual)
            wires[mapped] = actual


@pytest.mark.parametrize("separate_invocations", [False, True])
def test_mixed_precision_exports_use_distinct_typed_auxiliary_models(
    *,
    tmp_path: Path,
    separate_invocations: bool,
) -> None:
    models = []
    for name, dtype in [("detector", TritonDataType.TYPE_FP32), ("detector_trt", TritonDataType.TYPE_FP16)]:
        model = tmp_path / name
        model.mkdir()
        config = TritonModelConfig(
            name=name,
            platform="onnxruntime_onnx",
            max_batch_size=8,
            inputs=[TritonTensorSpec(name="images", data_type=dtype, dims=[3, 640, 640])],
            outputs=[TritonTensorSpec(name="output0", data_type=dtype, dims=[84, 8400])],
        )
        (model / "config.pbtxt").write_text(config.to_pbtxt())
        models.append(model)
    invocations = [[model] for model in models] if separate_invocations else [models]
    for exported in invocations:
        _generate_postprocess_models(
            tmp_path,
            exported,
            generate_nms=True,
            generate_rescale=True,
            generate_dali=True,
            end2end=False,
            target_size=(640, 640),
        )
    for name, expected_dtype in [
        ("detector", model_config_pb2.TYPE_FP32),
        ("detector_trt", model_config_pb2.TYPE_FP16),
    ]:
        ensemble = model_config_pb2.ModelConfig()
        text_format.Parse((tmp_path / f"{name}_worker" / "config.pbtxt").read_text(), ensemble)
        auxiliary_name = ensemble.ensemble_scheduling.step[2].model_name
        auxiliary = model_config_pb2.ModelConfig()
        text_format.Parse((tmp_path / auxiliary_name / "config.pbtxt").read_text(), auxiliary)
        assert auxiliary.input[0].data_type == expected_dtype
        assert auxiliary_name == f"{name}_worker_nms"
        assert ensemble.ensemble_scheduling.step[-1].model_name == f"{name}_worker_rescale"
