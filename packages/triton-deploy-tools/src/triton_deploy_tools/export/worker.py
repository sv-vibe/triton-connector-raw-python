"""Build encoded-image ensembles matching the public worker model contract.

These builders carry geometry internally so the worker sends only encoded bytes.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict, Unpack

from pydantic import BaseModel
from triton_contracts.models import ModelSpec

from triton_deploy_tools.export.dali import DaliPipelineConfig, generate_dali_pipeline_script
from triton_deploy_tools.export.nms import NmsModelConfig, build_nms_model_config
from triton_deploy_tools.models import (
    EnsembleStep,
    EnsembleStepMapping,
    TritonDataType,
    TritonInstanceKind,
    TritonModelConfig,
    TritonTensorSpec,
)


class TritonProfile(BaseModel):
    """Explicit server/client versions; profile choice does not deploy anything."""

    server_image: str
    client_version: str


PROFILES = {
    "25.03": TritonProfile(server_image="nvcr.io/nvidia/tritonserver:25.03-py3", client_version="2.56.*"),
    "26.09": TritonProfile(server_image="nvcr.io/nvidia/tritonserver:26.09-py3", client_version="2.73.*"),
}


def _tensor(name: str, dims: list[int], *, encoded: bool = False) -> TritonTensorSpec:
    return TritonTensorSpec(
        name=name,
        dims=dims,
        data_type=TritonDataType.TYPE_UINT8 if encoded else TritonDataType.TYPE_FP32,
    )


def _geometry_tensor(name: str, profile: str) -> TritonTensorSpec:
    # DALI backend versions expose per-sample scalar outputs with different ranks.
    return _tensor(name, [1] if profile == "25.03" else [1, 1])


def _step(name: str, inputs: dict[str, str], outputs: dict[str, str]) -> EnsembleStep:
    return EnsembleStep(
        model_name=name,
        model_version=-1,
        input_map=[EnsembleStepMapping(key=key, value=value) for key, value in inputs.items()],
        output_map=[EnsembleStepMapping(key=key, value=value) for key, value in outputs.items()],
    )


def _write_config(root: Path, config: TritonModelConfig) -> Path:
    model = root / config.name
    (model / "1").mkdir(parents=True, exist_ok=True)
    (model / "config.pbtxt").write_text(config.to_pbtxt())
    return model


def _detection_script(config: DaliPipelineConfig) -> str:
    script = generate_dali_pipeline_script(config)
    # Geometry uses the same rounded resized dimensions as the pixel pipeline.
    return script.replace(
        "    return normalized",
        """    pad_left = dmath.floor((target_w - new_w) / 2)
    pad_top = dmath.floor((target_h - new_h) / 2)
    return (normalized, fn.cast(scale, dtype=types.FLOAT),
            fn.cast(pad_left, dtype=types.FLOAT), fn.cast(pad_top, dtype=types.FLOAT))""",
    )


def _classification_script(config: DaliPipelineConfig) -> str:
    return (
        """import nvidia.dali.fn as fn
import nvidia.dali.math as dmath
import nvidia.dali.types as types
from nvidia.dali.pipeline import pipeline_def
from nvidia.dali.plugin.triton import autoserialize


@autoserialize
@pipeline_def(batch_size=1, num_threads=NUM_THREADS, device_id=0, prefetch_queue_depth=PREFETCH_DEPTH)
def pipe():
    encoded = fn.external_source(device="cpu", name="INPUT_0")
    image = fn.decoders.image(encoded, device="mixed", output_type=types.RGB, affine=DECODER_AFFINE)
    shape = fn.peek_image_shape(encoded)
    height = fn.cast(fn.slice(shape, 0, 1, axes=[0],
                              normalized_anchor=False, normalized_shape=False), dtype=types.FLOAT64)
    width = fn.cast(fn.slice(shape, 1, 1, axes=[0],
                             normalized_anchor=False, normalized_shape=False), dtype=types.FLOAT64)
    short = dmath.min(height, width)
    new_h = fn.cast(dmath.floor(height * 256 / short), dtype=types.INT32)
    new_w = fn.cast(dmath.floor(width * 256 / short), dtype=types.INT32)
    resized = fn.resize(image, resize_y=fn.cast(new_h, dtype=types.FLOAT), resize_x=fn.cast(new_w, dtype=types.FLOAT),
                        interp_type=types.INTERP_LINEAR, antialias=False)
    start_h = fn.cast(dmath.floor((new_h - 224) / 2), dtype=types.INT32)
    start_w = fn.cast(dmath.floor((new_w - 224) / 2), dtype=types.INT32)
    cropped = fn.slice(resized, fn.cat(start_h, start_w), [224, 224], axes=[0, 1],
                       normalized_anchor=False, normalized_shape=False)
    normalized = fn.crop_mirror_normalize(
        cropped, mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375],
        output_layout="CHW", dtype=types.FLOAT)
    return normalized
""".replace("DECODER_AFFINE", str(config.decoder_affine))
        .replace("NUM_THREADS", str(config.num_threads))
        .replace("PREFETCH_DEPTH", str(config.prefetch_queue_depth))
    )


def _validate_nms(nms: NmsModelConfig | None, kind: str, *, end2end: bool) -> None:
    if nms is not None and (kind != "detection" or end2end):
        raise ValueError("Explicit NMS configuration requires non-end-to-end detection")


def _inference_dtype(dtype: TritonDataType) -> TritonDataType:
    if dtype not in {TritonDataType.TYPE_FP16, TritonDataType.TYPE_FP32}:
        raise ValueError("Inference tensors support FP16 or FP32 only")
    return dtype


@dataclass(frozen=True)
class WorkerPipelinePlan:
    """Complete model graph and script choices before repository writes."""

    manifest: ModelSpec
    profile: TritonProfile
    preprocessing: TritonModelConfig
    dali: DaliPipelineConfig
    postprocessors: tuple[tuple[TritonModelConfig, str], ...]
    ensemble: TritonModelConfig


class WorkerPipelineOptions(TypedDict, total=False):
    """Independent model I/O and deployment parameters for the repository writer."""

    kind: Literal["detection", "classification"]
    profile: Literal["25.03", "26.09"]
    target_size: tuple[int, int]
    end2end: bool
    nms: NmsModelConfig | None
    num_classes: int
    inference_input: str | None
    inference_output: str | None
    inference_input_dtype: TritonDataType
    inference_output_dtype: TritonDataType
    decoder_affine: bool
    dali_num_threads: int
    dali_prefetch_queue_depth: int
    preprocess_instance_count: int
    nms_instance_count: int
    rescale_instance_count: int
    classification_instance_count: int


def plan_worker_pipeline(  # noqa: PLR0913 - explicit worker graph options.
    inference_name: str,
    *,
    kind: Literal["detection", "classification"] = "detection",
    profile: Literal["25.03", "26.09"] = "26.09",
    target_size: tuple[int, int] = (640, 640),
    end2end: bool = False,
    nms: NmsModelConfig | None = None,
    num_classes: int = 1000,
    inference_input: str | None = None,
    inference_output: str | None = None,
    inference_input_dtype: TritonDataType = TritonDataType.TYPE_FP32,
    inference_output_dtype: TritonDataType = TritonDataType.TYPE_FP32,
    decoder_affine: bool = False,
    dali_num_threads: int = 4,
    dali_prefetch_queue_depth: int = 2,
    preprocess_instance_count: int = 1,
    nms_instance_count: int = 1,
    rescale_instance_count: int = 1,
    classification_instance_count: int = 1,
) -> WorkerPipelinePlan:
    """Validate all stages and plan a graph without reading or writing files."""
    _validate_nms(nms, kind, end2end=end2end)
    input_dtype = _inference_dtype(inference_input_dtype)
    output_dtype = _inference_dtype(inference_output_dtype)
    if profile not in PROFILES:
        raise ValueError(f"Unsupported Triton profile: {profile}")
    if min(target_size) <= 0 or num_classes <= 0:
        raise ValueError("Target dimensions and number of classes must be positive")
    if min(nms_instance_count, rescale_instance_count, classification_instance_count) <= 0:
        raise ValueError("Postprocessing instance counts must be positive")
    dali_config = DaliPipelineConfig(
        target_size=target_size,
        output_data_type=input_dtype,
        decoder_affine=decoder_affine,
        num_threads=dali_num_threads,
        prefetch_queue_depth=dali_prefetch_queue_depth,
        instance_count=preprocess_instance_count,
    )
    preprocess = f"{inference_name}_worker_preprocess"
    name = f"{inference_name}_worker"
    output = "OUTPUT_CLASSIFICATION" if kind == "classification" else "OUTPUT_DETECTIONS"
    input_name = inference_input or ("input" if kind == "classification" else "images")
    raw_output = inference_output or ("output" if kind == "classification" else "output0")
    preprocessing_outputs = [
        _tensor("OUTPUT_0", [1, 3, 224, 224] if kind == "classification" else [1, 3, *target_size])
    ]
    output_map = {"OUTPUT_0": "preprocessed"}
    if kind == "detection":
        for tensor_name, intermediate in [("SCALE", "scale"), ("PAD_LEFT", "pad_left"), ("PAD_TOP", "pad_top")]:
            preprocessing_outputs.append(_geometry_tensor(tensor_name, profile))
            output_map[tensor_name] = intermediate
    preprocessing_outputs[0] = preprocessing_outputs[0].model_copy(update={"data_type": input_dtype})
    preprocessing_config = TritonModelConfig(
        name=preprocess,
        backend="dali",
        max_batch_size=0,
        inputs=[_tensor("INPUT_0", [1, -1], encoded=True)],
        outputs=preprocessing_outputs,
        instance_kind=TritonInstanceKind.KIND_GPU,
        instance_count=preprocess_instance_count,
    )
    postprocessors: list[tuple[TritonModelConfig, str]] = []
    steps = [
        _step(preprocess, {"INPUT_0": "INPUT_IMAGE"}, output_map),
        _step(inference_name, {input_name: "preprocessed"}, {raw_output: "raw"}),
    ]
    if kind == "classification":
        postprocess_name = f"{inference_name}_worker_classification"
        classification_config = TritonModelConfig(
            name=postprocess_name,
            backend="python",
            max_batch_size=0,
            inputs=[TritonTensorSpec(name="INPUT_LOGITS", data_type=output_dtype, dims=[1, num_classes])],
            outputs=[_tensor("OUTPUT_CLASSIFICATION", [num_classes])],
            instance_kind=TritonInstanceKind.KIND_CPU,
            instance_count=classification_instance_count,
        )
        postprocessors.append((classification_config, "classification_postprocess.py"))
        steps.append(_step(postprocess_name, {"INPUT_LOGITS": "raw"}, {"OUTPUT_CLASSIFICATION": output}))
    if kind == "detection":
        rescale_name = f"{inference_name}_worker_rescale"
        rescale_config = TritonModelConfig(
            name=rescale_name,
            backend="python",
            max_batch_size=0,
            inputs=[
                TritonTensorSpec(
                    name="DETECTIONS",
                    data_type=output_dtype if end2end else TritonDataType.TYPE_FP32,
                    dims=[1, -1, 6],
                ),
                _geometry_tensor("SCALE", profile),
                _geometry_tensor("PAD_LEFT", profile),
                _geometry_tensor("PAD_TOP", profile),
            ],
            outputs=[_tensor("RESCALED_DETECTIONS", [-1, 6])],
            parameters={"squeeze_batch": "true"},
            instance_kind=TritonInstanceKind.KIND_CPU,
            instance_count=rescale_instance_count,
        )
        postprocessors.append((rescale_config, "rescale_postprocess.py"))
        rescale_input = "raw"
        if not end2end:
            nms_config = build_nms_model_config(nms or NmsModelConfig()).model_copy(
                update={"name": f"{inference_name}_worker_nms", "instance_count": nms_instance_count},
            )
            nms_config.inputs[0] = nms_config.inputs[0].model_copy(update={"data_type": output_dtype})
            postprocessors.append((nms_config, "nms_postprocess.py"))
            steps.append(_step(nms_config.name, {"INPUT_0": "raw"}, {"OUTPUT_0": "filtered"}))
            rescale_input = "filtered"
        steps.append(
            _step(
                rescale_name,
                {"DETECTIONS": rescale_input, "SCALE": "scale", "PAD_LEFT": "pad_left", "PAD_TOP": "pad_top"},
                {"RESCALED_DETECTIONS": output},
            )
        )
    config = TritonModelConfig(
        name=name,
        platform="ensemble",
        max_batch_size=0,
        inputs=[_tensor("INPUT_IMAGE", [1, -1], encoded=True)],
        outputs=[_tensor(output, [num_classes] if kind == "classification" else [-1, 6])],
        ensemble_scheduling=steps,
    )
    return WorkerPipelinePlan(
        manifest=ModelSpec(name=name, kind=kind, output_name=output, input_shape=(1, -1)),
        profile=PROFILES[profile],
        preprocessing=preprocessing_config,
        dali=dali_config,
        postprocessors=tuple(postprocessors),
        ensemble=config,
    )


def write_worker_pipeline(repository_root: Path, plan: WorkerPipelinePlan) -> ModelSpec:
    """Materialize one validated plan, resolving packaged templates before creating files."""
    script = (
        _classification_script(plan.dali) if plan.manifest.kind == "classification" else _detection_script(plan.dali)
    )
    if plan.manifest.kind == "classification" and plan.dali.output_data_type == TritonDataType.TYPE_FP16:
        script = script.replace('output_layout="CHW", dtype=types.FLOAT)', 'output_layout="CHW", dtype=types.FLOAT16)')
    sources = [(model, (Path(__file__).parent / "scripts" / code).read_text()) for model, code in plan.postprocessors]
    pre_dir = _write_config(repository_root, plan.preprocessing)
    (pre_dir / "1" / "dali.py").write_text(script)
    for model, source in sources:
        directory = _write_config(repository_root, model)
        (directory / "1" / "model.py").write_text(source)
    ensemble_dir = _write_config(repository_root, plan.ensemble)
    (ensemble_dir / "manifest.json").write_text(plan.manifest.model_dump_json(indent=2))
    (ensemble_dir / "profile.json").write_text(json.dumps(plan.profile.model_dump(), indent=2))
    return plan.manifest


def build_worker_pipeline(
    repository_root: Path, inference_name: str, **options: Unpack[WorkerPipelineOptions]
) -> ModelSpec:
    """Plan and write an encoded-image pipeline. Inference input and output default to FP32 independently."""
    return write_worker_pipeline(repository_root, plan_worker_pipeline(inference_name, **options))
