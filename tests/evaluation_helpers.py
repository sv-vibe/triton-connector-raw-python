"""Reproducible serving snapshots for evaluation provenance fixtures."""

import hashlib
from typing import Literal

from triton_deploy_tools.benchmarks.coco import PairedServingProvenance, ServingProvenance
from triton_deploy_tools.export.nms import NmsModelConfig, build_nms_model_config


def serving_snapshot(
    precision: Literal["fp32", "fp16"],
    confidence: float,
    *,
    profile: Literal["25.03", "26.09"] = "25.03",
    corpus: dict[str, str] | None = None,
) -> ServingProvenance:
    config = (
        build_nms_model_config(NmsModelConfig(confidence_threshold=confidence))
        .model_copy(update={"name": "fixture_worker_nms"})
        .to_pbtxt()
    )
    return ServingProvenance(
        profile=profile,
        precision=precision,
        server_image_id="sha256:" + ("f" if profile == "25.03" else "e") * 64,
        corpus_sha256=corpus or {"image.jpg": "a" * 64},
        artifact_sha256={
            "model.onnx": ("c" if precision == "fp32" else "d") * 64,
            "fixture_worker_nms/config.pbtxt": hashlib.sha256(config.encode()).hexdigest(),
            "fixture_worker_preprocess/1/dali.py": "b" * 64,
        },
        nms_config_path="fixture_worker_nms/config.pbtxt",
        nms_config=config,
    )


def serving_pair(
    precision: Literal["fp32", "fp16"],
    *,
    profile: Literal["25.03", "26.09"] = "25.03",
    corpus: dict[str, str] | None = None,
) -> PairedServingProvenance:
    return PairedServingProvenance(
        operating=serving_snapshot(precision, 0.25, profile=profile, corpus=corpus),
        ap=serving_snapshot(precision, 0.001, profile=profile, corpus=corpus),
    )
