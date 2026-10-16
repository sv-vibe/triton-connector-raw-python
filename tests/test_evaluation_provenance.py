"""AP and operating inference must identify the same serving path and image bytes."""

import hashlib

import pytest
from triton_deploy_tools.benchmarks.coco import (
    PairedServingProvenance,
    ServingProvenance,
    compare_serving_provenance,
)
from triton_deploy_tools.export.nms import NmsModelConfig, build_nms_model_config


def _snapshot(confidence: float, **changes: object) -> ServingProvenance:
    config = (
        build_nms_model_config(NmsModelConfig(confidence_threshold=confidence))
        .model_copy(update={"name": "fixture_worker_nms"})
        .to_pbtxt()
    )
    return ServingProvenance.model_validate(
        {
            "profile": "25.03",
            "precision": "fp16",
            "server_image_id": "sha256:" + "f" * 64,
            "corpus_sha256": {"image.jpg": "a" * 64},
            "artifact_sha256": {
                "model.onnx": "b" * 64,
                "fixture_worker_nms/config.pbtxt": hashlib.sha256(config.encode()).hexdigest(),
                "fixture_worker_preprocess/1/dali.py": "c" * 64,
                "tensorrt-build.json": "e" * 64,
            },
            "nms_config_path": "fixture_worker_nms/config.pbtxt",
            "nms_config": config,
            **changes,
        }
    )


def test_only_confidence_may_differ_between_operating_and_ap() -> None:
    pair = PairedServingProvenance(operating=_snapshot(0.25), ap=_snapshot(0.001))
    assert not compare_serving_provenance(pair)


@pytest.mark.parametrize(
    "drift", ["weights", "preprocess", "manifest", "server", "corpus", "nms", "profile", "precision"]
)
def test_ap_identity_drift_fails_closed(drift: str) -> None:
    operating, ap = _snapshot(0.25), _snapshot(0.001)
    if drift in {"weights", "preprocess", "manifest"}:
        artifacts = dict(ap.artifact_sha256)
        path = {
            "weights": "model.onnx",
            "preprocess": "fixture_worker_preprocess/1/dali.py",
            "manifest": "tensorrt-build.json",
        }[drift]
        artifacts[path] = "d" * 64
        ap = ap.model_copy(update={"artifact_sha256": artifacts})
    elif drift == "nms":
        config = ap.nms_config.replace('"0.45"', '"0.9"')
        artifacts = {**ap.artifact_sha256, ap.nms_config_path: hashlib.sha256(config.encode()).hexdigest()}
        ap = ap.model_copy(update={"nms_config": config, "artifact_sha256": artifacts})
    else:
        update = {
            "server": {"server_image_id": "sha256:" + "e" * 64},
            "corpus": {"corpus_sha256": {"image.jpg": "e" * 64}},
            "profile": {"profile": "26.09"},
            "precision": {"precision": "fp32"},
        }[drift]
        ap = ap.model_copy(update=update)
    assert compare_serving_provenance(PairedServingProvenance(operating=operating, ap=ap))


@pytest.mark.parametrize("field", ["corpus_sha256", "artifact_sha256", "server_image_id"])
def test_snapshot_rejects_malformed_hashes(field: str) -> None:
    value = "THIS IS NOT A HASH" if field == "server_image_id" else {"image.jpg": "THIS IS NOT A HASH"}
    with pytest.raises(ValueError, match="pattern"):
        _snapshot(0.25, **{field: value})


def test_nms_config_text_must_match_its_artifact_digest() -> None:
    with pytest.raises(ValueError, match="NMS config"):
        _snapshot(0.25, nms_config="unrelated configuration")
