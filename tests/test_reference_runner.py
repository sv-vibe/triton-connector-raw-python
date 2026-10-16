"""Portable reference configuration and owned repository preparation."""

import hashlib
import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError
from triton_connector.api import encode_outcome
from triton_contracts.events import Outcome, RawMessage
from triton_contracts.models import ModelSpec
from triton_deploy_tools.benchmarks.coco import COCO_CATEGORY_IDS, COCO_CATEGORY_NAMES, ServingProvenance
from triton_deploy_tools.benchmarks.parity import ParityThresholds, compare_detection_parity
from triton_deploy_tools.benchmarks.performance import PerformanceConfig, PerformancePhase, PerformanceResult
from triton_deploy_tools.benchmarks.tuning import CandidateMeasurement, PerformanceCandidate, TuningConfig
from triton_deploy_tools.export.nms import NmsModelConfig
from triton_deploy_tools.models.detection import Detection, ImageDetectionResult

from scripts.benchmark_reference import (
    ReferenceConfig,
    ReferenceRunner,
    _OwnedTransport,
    _Ports,
    batch_executions,
    confirm_measurements,
    measurement,
    prepare_repository,
)
from tests.evaluation_helpers import serving_snapshot


def _config(root: Path, **updates: object) -> ReferenceConfig:
    return ReferenceConfig.model_validate(
        {"repository": root / "source", "image_dir": root / "images", "checkpoint": root / "weights.pt", **updates}
    )


def _source(root: Path, *, dtype: str = "TYPE_FP32", max_batch_size: int = 16) -> str:
    directory = root / "source" / "yolo11s_fp32"
    (directory / "1").mkdir(parents=True)
    (directory / "1" / "model.onnx").write_bytes(b"model")
    text = (
        f'name: "yolo11s_fp32"\nplatform: "onnxruntime_onnx"\nmax_batch_size: {max_batch_size}\n'
        f'input [{{name: "images" data_type: {dtype} dims: [3, -1, -1]}}]\n'
        f'output [{{name: "output0" data_type: {dtype} dims: [-1, -1]}}]\n'
        "instance_group [{kind: KIND_GPU count: 1}]\ndynamic_batching {max_queue_delay_microseconds: 2000}"
    )
    (directory / "config.pbtxt").write_text(text)
    return text


def test_preparation_preserves_source_and_single_image_ensemble(tmp_path: Path) -> None:
    original = _source(tmp_path)
    destination = tmp_path / "owned"
    spec = prepare_repository(destination, _config(tmp_path), PerformanceCandidate())
    assert spec.max_batch_size == 0
    assert spec.input_shape == (1, -1)
    assert "dynamic_batching" not in (destination / "yolo11s_fp32" / "config.pbtxt").read_text()
    assert (tmp_path / "source" / "yolo11s_fp32" / "config.pbtxt").read_text() == original


def test_preparation_applies_only_server_batch_and_component_settings(tmp_path: Path) -> None:
    _source(tmp_path)
    destination = tmp_path / "owned"
    prepare_repository(
        destination,
        _config(tmp_path),
        PerformanceCandidate(
            triton_max_batch_size=4,
            triton_queue_delay_us=1000,
            instance_count=2,
            dali_num_threads=8,
            dali_prefetch_queue_depth=1,
        ),
    )
    inner = (destination / "yolo11s_fp32" / "config.pbtxt").read_text()
    assert "max_batch_size: 4" in inner
    assert "max_queue_delay_microseconds: 1000" in inner
    assert "count: 2" in inner
    assert "max_batch_size: 0" in (destination / "yolo11s_fp32_worker" / "config.pbtxt").read_text()


@pytest.mark.parametrize(("dtype", "max_batch"), [("TYPE_FP16", 16), ("TYPE_FP32", 1)])
def test_preparation_rejects_wrong_precision_and_insufficient_capacity(
    tmp_path: Path, dtype: str, max_batch: int
) -> None:
    _source(tmp_path, dtype=dtype, max_batch_size=max_batch)
    with pytest.raises(ValueError, match=r"capacity|precision"):
        prepare_repository(tmp_path / "owned", _config(tmp_path), PerformanceCandidate(triton_max_batch_size=4))


@pytest.mark.parametrize("rates", [[], [0], [30, 20], [30, 30], [float("inf")]])
def test_reference_rejects_unusable_rate_sweeps(tmp_path: Path, rates: list[float]) -> None:
    with pytest.raises(ValidationError):
        _config(tmp_path, offered_rates_fps=rates)


def test_inconsistent_latency_limits_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="p99 limits"):
        _config(tmp_path, tuning={"p99_limit_ms": 100})


@pytest.mark.parametrize("name", ["../model", "..", "."])
def test_path_escaping_model_names_are_rejected(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValidationError, match="path components"):
        _config(tmp_path, fp32_model=name)


def test_batch_statistics_require_actual_multi_image_executions() -> None:
    assert (
        batch_executions(
            {
                "triton": {
                    "model_stats": [
                        {
                            "batch_stats": [
                                {"batch_size": "1", "compute_infer": {"count": "100"}},
                                {"batch_size": "4", "compute_infer": {"count": "7"}},
                                {"batch_size": "8", "compute_infer": {"count": "3"}},
                            ]
                        }
                    ]
                }
            }
        )
        == 10
    )
    assert batch_executions({}) == 0


class _Redis:
    def __init__(self, source_stream: str) -> None:
        self.source_stream = source_stream
        self.deleted: list[tuple[str, bytes | str]] = []
        self.executed = False

    async def xread(
        self, _streams: dict[str, str], *, count: int, block: int
    ) -> list[tuple[bytes, list[tuple[bytes, dict[bytes, bytes]]]]]:
        assert count > 0
        assert block > 0
        outcome = Outcome(RawMessage(self.source_stream, "1-0", {}), "completed")
        return [(b"outputs", [(b"2-0", {b"data": encode_outcome(outcome)})])]

    def pipeline(self, *, transaction: bool) -> "_Redis":
        assert not transaction
        return self

    def xdel(self, stream: str, entry_id: bytes | str) -> None:
        self.deleted.append((stream, entry_id))

    async def execute(self) -> None:
        self.executed = True


async def test_owned_transport_reclaims_only_completed_source_and_output(monkeypatch: pytest.MonkeyPatch) -> None:
    redis = _Redis("inputs")
    monkeypatch.setattr(
        "scripts.benchmark_reference.sdk",
        lambda *_: SimpleNamespace(Redis=SimpleNamespace(from_url=lambda *_args, **_kwargs: redis)),
    )
    transport = _OwnedTransport(PerformanceConfig(input_stream="inputs", output_stream="outputs"))
    outcomes = await transport.receive()
    assert outcomes[0].source.entry_id == "1-0"
    assert redis.deleted == [("inputs", "1-0"), ("outputs", b"2-0")]
    assert redis.executed


async def test_owned_transport_refuses_to_delete_an_unexpected_source(monkeypatch: pytest.MonkeyPatch) -> None:
    redis = _Redis("unrelated")
    monkeypatch.setattr(
        "scripts.benchmark_reference.sdk",
        lambda *_: SimpleNamespace(Redis=SimpleNamespace(from_url=lambda *_args, **_kwargs: redis)),
    )
    transport = _OwnedTransport(PerformanceConfig(input_stream="inputs", output_stream="outputs"))
    with pytest.raises(ValueError, match="unexpected source"):
        await transport.receive()
    assert not redis.deleted
    assert not redis.executed


def _result(*, ignored_results: int = 0, wall_time_s: float = 1.0) -> PerformanceResult:
    phase = PerformancePhase(
        duration_s=1,
        wall_time_s=wall_time_s,
        offered=100,
        submitted=100,
        succeeded=100,
        failed=0,
        missing=0,
        unsubmitted=0,
        ignored_results=ignored_results,
        throughput_fps=100 / wall_time_s,
        p50_latency_ms=10,
        p95_latency_ms=20,
        p99_latency_ms=30,
        p99_submission_lateness_ms=0,
        max_submission_lateness_ms=0,
        max_backlog=1,
        backlog_growth_per_s=0,
        resource_peaks={"rss_bytes": 100, "gpu_memory_bytes": 200},
        observation_start={},
        observation_end={},
        rejection_reasons=(),
        sustainable=True,
    )
    return PerformanceResult(
        config=PerformanceConfig(),
        corpus_sha256={},
        environment={},
        warmup=None,
        repetitions=(phase,),
        sustainable=True,
    )


def _measurement(*, ignored_results: int = 0, wall_time_s: float = 1.0) -> CandidateMeasurement:
    return measurement(_result(ignored_results=ignored_results, wall_time_s=wall_time_s), parity_passed=True)


def test_final_confirmation_rejects_ignored_results_despite_sustainable_flag() -> None:
    decision = confirm_measurements(
        _measurement(),
        _measurement(ignored_results=1, wall_time_s=0.5),
        baseline_config=PerformanceCandidate(),
        candidate_config=PerformanceCandidate(precision="fp16"),
        tuning=TuningConfig(),
    )
    assert decision.relative_improvement == 1.0
    assert not decision.passed
    assert "request/result accounting is incomplete" in decision.rejections["candidate"]


@pytest.mark.parametrize("gate", ["parity_passed", "memory_passed", "backlog_stable", "accounting_complete"])
def test_final_confirmation_reuses_all_mandatory_gates(gate: str) -> None:
    decision = confirm_measurements(
        _measurement(),
        _measurement(wall_time_s=0.5).model_copy(update={gate: False}),
        baseline_config=PerformanceCandidate(),
        candidate_config=PerformanceCandidate(precision="fp16"),
        tuning=TuningConfig(),
    )
    assert not decision.passed
    assert decision.rejections["candidate"]


def test_final_confirmation_accepts_fp16_without_server_batches_when_maximum_is_one() -> None:
    decision = confirm_measurements(
        _measurement(),
        _measurement(wall_time_s=0.5),
        baseline_config=PerformanceCandidate(),
        candidate_config=PerformanceCandidate(precision="fp16"),
        tuning=TuningConfig(),
    )
    assert decision.passed


def test_every_fresh_server_runs_full_parity_before_probes_and_confirmation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner = object.__new__(ReferenceRunner)
    runner.config = _config(tmp_path, offered_rates_fps=[30])
    runner.baseline_predictions = None
    runner.ids = ["image.jpg"]
    runner.images = ()
    runner.probes = []
    calls: list[str] = []
    changed = False
    spec = ModelSpec(name="fixture")
    ports = _Ports.model_validate({f"{port}/tcp": [{"HostPort": "1"}] for port in (8000, 8001, 8002)})

    @contextmanager
    def serve(_candidate: PerformanceCandidate) -> Generator[tuple[ModelSpec, _Ports, dict[str, str]]]:
        yield spec, ports, {"model.onnx": "same-artifact"}

    async def predict(_spec: ModelSpec, concurrency: int) -> tuple[list[ImageDetectionResult], list[str]]:
        calls.append(f"parity:{concurrency}")
        detections = [Detection(x1=0, y1=0, x2=10, y2=10, confidence=0.9, class_id=1)] if changed else []
        return [ImageDetectionResult(image_path="image.jpg", model_name="fixture", detections=detections)], []

    async def measure(
        _candidate: PerformanceCandidate, _spec: ModelSpec, _ports: _Ports, _rate: float, *, probe: bool
    ) -> PerformanceResult:
        calls.append("probe" if probe else "confirmation")
        return _result()

    monkeypatch.setattr(runner, "_serve", serve)
    monkeypatch.setattr(runner, "_predict", predict)
    monkeypatch.setattr(runner, "_measure", measure)
    runner.evaluate(PerformanceCandidate())
    runner.evaluate(PerformanceCandidate(max_images=16))
    _, confirmed_parity = runner._confirm(PerformanceCandidate())
    assert confirmed_parity.passed
    assert calls == ["parity:8", "probe", "parity:16", "probe", "parity:8", "confirmation"]
    changed = True
    with pytest.raises(ValueError, match="fresh full-corpus parity"):
        runner._confirm(PerformanceCandidate())
    assert calls[-1] == "parity:8"


def test_precision_threshold_overrides_preserve_strict_defaults(tmp_path: Path) -> None:
    config = _config(tmp_path, parity_by_precision={"fp16": {"min_precision": 0.98}})
    assert config.parity_thresholds("fp16").min_precision == 0.98
    assert config.parity_thresholds("fp32").min_precision == 0.99


@pytest.mark.parametrize("unmatched", [3, 4])
@pytest.mark.parametrize("gate", ["precision", "recall"])
def test_tensorrt_example_accepts_bounded_fp16_drift(unmatched: int, gate: str) -> None:
    config = ReferenceConfig.model_validate(yaml.safe_load(Path("examples/reference-tensorrt-fp16.yaml").read_text()))
    assert config.profile == "26.09"
    assert config.parity_thresholds("fp32") == ParityThresholds()
    full = [Detection(x1=0, y1=0, x2=10, y2=10, confidence=0.9, class_id=index) for index in range(200)]
    fewer = full[:-unmatched]
    baseline = [ImageDetectionResult(image_path="image.jpg", model_name="fp32", detections=full)]
    candidate = [ImageDetectionResult(image_path="image.jpg", model_name="fp16", detections=fewer)]
    if gate == "precision":
        baseline, candidate = candidate, baseline
    report = compare_detection_parity(
        baseline, candidate, expected_image_ids=["image.jpg"], thresholds=config.parity_thresholds("fp16")
    )
    assert report.passed is (unmatched == 3)
    assert not compare_detection_parity(baseline, candidate, expected_image_ids=["image.jpg"]).passed


@pytest.mark.parametrize("failed", [False, True])
def test_tensorrt_example_rejects_incomplete_images(*, failed: bool) -> None:
    config = ReferenceConfig.model_validate(yaml.safe_load(Path("examples/reference-tensorrt-fp16.yaml").read_text()))
    images = [ImageDetectionResult(image_path="image.jpg", model_name="fp32", detections=[])]
    report = compare_detection_parity(
        images,
        images if failed else [],
        expected_image_ids=["image.jpg"],
        thresholds=config.parity_thresholds("fp16"),
        failed_image_ids=["image.jpg"] if failed else [],
    )
    assert not report.passed
    assert any(("failed image IDs" if failed else "candidate missing image IDs") in issue for issue in report.issues)


def test_parity_only_uses_owned_lifecycle_without_performance(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = object.__new__(ReferenceRunner)
    runner.config = _config(tmp_path)
    runner.checkpoint_sha256 = "a" * 64
    runner.ids = ["image.jpg"]
    runner.images = (SimpleNamespace(sha256="b" * 64),)
    calls: list[str] = []
    ports = _Ports.model_validate({f"{port}/tcp": [{"HostPort": "1"}] for port in (8000, 8001, 8002)})

    @contextmanager
    def serve(candidate: PerformanceCandidate) -> Generator[tuple[ModelSpec, _Ports, dict[str, str]]]:
        calls.append(candidate.precision)
        yield ModelSpec(name=candidate.precision), ports, {}

    async def predict(spec: ModelSpec, _concurrency: int) -> tuple[list[ImageDetectionResult], list[str]]:
        return [ImageDetectionResult(image_path="image.jpg", model_name=spec.name, detections=[])], []

    monkeypatch.setattr(runner, "_serve", serve)
    monkeypatch.setattr(runner, "_predict", predict)
    report = runner.run_parity()
    assert report.passed
    assert calls == ["fp32", "fp16"]
    assert report.trials[1].parity.thresholds == runner.config.parity_thresholds("fp16")
    assert report.trials[0].predictions[0].image_path == "image.jpg"


def test_preparation_uses_explicit_ap_nms_without_altering_default(tmp_path: Path) -> None:
    _source(tmp_path)
    prepare_repository(
        tmp_path / "ap", _config(tmp_path), PerformanceCandidate(), nms=NmsModelConfig(confidence_threshold=0.001)
    )
    prepare_repository(tmp_path / "normal", _config(tmp_path), PerformanceCandidate())
    ap = (tmp_path / "ap/yolo11s_fp32_worker_nms/config.pbtxt").read_text()
    normal = (tmp_path / "normal/yolo11s_fp32_worker_nms/config.pbtxt").read_text()
    assert 'string_value: "0.001"' in ap
    assert 'string_value: "0.25"' in normal


def test_search_and_confirmation_share_precision_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = object.__new__(ReferenceRunner)
    runner.config = _config(
        tmp_path, offered_rates_fps=[30], parity_by_precision={"fp16": {"max_confidence_difference": 0.03}}
    )
    runner.ids = ["image.jpg"]
    runner.images = ()
    runner.probes = []
    baseline = Detection(x1=0, y1=0, x2=10, y2=10, confidence=0.5, class_id=0)
    runner.baseline_predictions = [
        ImageDetectionResult(image_path="image.jpg", model_name="fp32", detections=[baseline])
    ]
    ports = _Ports.model_validate({f"{port}/tcp": [{"HostPort": "1"}] for port in (8000, 8001, 8002)})

    @contextmanager
    def serve(_candidate: PerformanceCandidate) -> Generator[tuple[ModelSpec, _Ports, dict[str, str]]]:
        yield ModelSpec(name="fp16"), ports, {}

    async def predict(_spec: ModelSpec, _concurrency: int) -> tuple[list[ImageDetectionResult], list[str]]:
        return [
            ImageDetectionResult(
                image_path="image.jpg",
                model_name="fp16",
                detections=[baseline.model_copy(update={"confidence": 0.525})],
            )
        ], []

    measurements: list[bool] = []

    async def measure(
        _candidate: PerformanceCandidate, _spec: ModelSpec, _ports: _Ports, _rate: float, *, probe: bool
    ) -> PerformanceResult:
        measurements.append(probe)
        return _result()

    monkeypatch.setattr(runner, "_serve", serve)
    monkeypatch.setattr(runner, "_predict", predict)
    monkeypatch.setattr(runner, "_measure", measure)
    candidate = PerformanceCandidate(precision="fp16")
    assert runner.evaluate(candidate).parity_passed
    _, confirmation = runner._confirm(candidate)
    assert confirmation.passed
    assert confirmation.thresholds == runner.probes[0].parity.thresholds
    assert confirmation.max_confidence_difference > runner.config.parity.max_confidence_difference

    assert measurements == [True, False]


def _drift_snapshot(snapshot: ServingProvenance, drift: str | None) -> ServingProvenance:
    if drift in {"weights", "preprocess"}:
        path = "model.onnx" if drift == "weights" else "fixture_worker_preprocess/1/dali.py"
        snapshot = snapshot.model_copy(update={"artifact_sha256": {**snapshot.artifact_sha256, path: "e" * 64}})
    elif drift == "nms":
        config = snapshot.nms_config.replace('"0.45"', '"0.9"')
        snapshot = snapshot.model_copy(
            update={
                "nms_config": config,
                "artifact_sha256": {
                    **snapshot.artifact_sha256,
                    snapshot.nms_config_path: hashlib.sha256(config.encode()).hexdigest(),
                },
            }
        )
    elif drift == "server":
        snapshot = snapshot.model_copy(update={"server_image_id": "sha256:" + "d" * 64})
    elif drift == "corpus":
        snapshot = snapshot.model_copy(update={"corpus_sha256": {"image.jpg": "e" * 64}})
    return snapshot


@pytest.mark.parametrize(
    ("failed_ap", "drift"),
    [
        (False, None),
        (True, None),
        (False, "weights"),
        (False, "preprocess"),
        (False, "server"),
        (False, "corpus"),
        (False, "nms"),
        (False, "missing"),
    ],
)
def test_annotation_mode_separates_operating_parity_and_ap_predictions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, failed_ap: bool, drift: str | None
) -> None:
    runner = object.__new__(ReferenceRunner)
    runner.config = _config(tmp_path)
    runner.checkpoint_sha256 = "a" * 64
    runner.ids = ["image.jpg"]
    runner.images = (SimpleNamespace(sha256="b" * 64),)
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "image.jpg", "width": 10, "height": 10}],
                "categories": [
                    {"id": category, "name": name}
                    for category, name in zip(COCO_CATEGORY_IDS, COCO_CATEGORY_NAMES, strict=True)
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0}
                ],
            }
        )
    )
    ports = _Ports.model_validate({f"{port}/tcp": [{"HostPort": "1"}] for port in (8000, 8001, 8002)})
    calls: list[tuple[str, float | None]] = []

    @contextmanager
    def serve(
        candidate: PerformanceCandidate, *, nms: NmsModelConfig | None = None
    ) -> Generator[tuple[ModelSpec, _Ports, dict[str, str]]]:
        calls.append((candidate.precision, nms.confidence_threshold if nms is not None else None))
        snapshot = serving_snapshot(
            candidate.precision,
            nms.confidence_threshold if nms is not None else 0.25,
            profile=runner.config.profile,
            corpus={"image.jpg": "b" * 64},
        )
        if nms is not None and candidate.precision == "fp16":
            snapshot = _drift_snapshot(snapshot, drift)
        ports.provenance = None if drift == "missing" else snapshot
        ports.image_id = snapshot.server_image_id
        yield ModelSpec(name=candidate.precision), ports, snapshot.artifact_sha256

    async def predict(spec: ModelSpec, _concurrency: int) -> tuple[list[ImageDetectionResult], list[str]]:
        if failed_ap and calls[-1][1] is not None:
            return [], ["image.jpg"]
        return [
            ImageDetectionResult(
                image_path="image.jpg",
                model_name=spec.name,
                detections=[Detection(x1=0, y1=0, x2=10, y2=10, confidence=0.9, class_id=0)],
            )
        ], []

    monkeypatch.setattr(runner, "_serve", serve)
    monkeypatch.setattr(runner, "_predict", predict)
    report = runner.run_parity(annotations=annotation_path)
    assert report.passed is (not failed_ap and drift is None)
    assert calls == [("fp32", None), ("fp16", None), ("fp32", 0.001), ("fp16", 0.001)]
    assert all(trial.parity.passed for trial in report.trials)
    if drift is not None:
        assert report.accuracy is None
        assert report.trials[1].ap_provenance_issues
    elif failed_ap:
        assert report.accuracy is None
        assert report.trials[1].ap_failed_image_ids == ["image.jpg"]
    else:
        assert report.accuracy is not None
        assert report.accuracy.baseline.inference.confidence_threshold == 0.001
        assert report.accuracy.passed


def test_owned_repository_snapshot_binds_actual_generated_nms(tmp_path: Path) -> None:
    _source(tmp_path)
    runner = object.__new__(ReferenceRunner)
    runner.config = _config(tmp_path)
    runner.ids = ["image.jpg"]
    runner.images = (SimpleNamespace(sha256="a" * 64),)
    ports = _Ports.model_validate({f"{port}/tcp": [{"HostPort": "1"}] for port in (8000, 8001, 8002)})
    ports.image_id = "sha256:" + "f" * 64

    @contextmanager
    def serve(root: Path, _config: ReferenceConfig) -> Generator[_Ports]:
        assert (root / "yolo11s_fp32/1/model.onnx").exists()
        yield ports

    runner.docker = SimpleNamespace(serve=serve)
    with runner._serve(PerformanceCandidate(), nms=NmsModelConfig(confidence_threshold=0.001)) as (
        _,
        served,
        artifacts,
    ):
        assert served.provenance is not None
        assert served.provenance.artifact_sha256 == artifacts
        assert served.provenance.nms_settings().confidence_threshold == 0.001
        assert served.provenance.corpus_sha256 == {"image.jpg": "a" * 64}
