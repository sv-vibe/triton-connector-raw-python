import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image, UnidentifiedImageError
from pydantic import JsonValue, ValidationError
from triton_connector.api import encode_outcome
from triton_contracts.events import ModelResult, Outcome, RawMessage
from triton_deploy_tools.benchmarks.performance import (
    PerformanceConfig,
    load_performance_config,
    run_performance_benchmark,
)
from triton_deploy_tools.benchmarks.performance_io import RedisPerformanceTransport
from triton_deploy_tools.cli import benchmark


class EchoTransport:
    def __init__(self, *, delay: float = 0.0, fail: bool = False, drop: bool = False) -> None:
        self.delay = delay
        self.fail = fail
        self.drop = drop
        self.queue: asyncio.Queue[Outcome] = asyncio.Queue()
        self.tasks: list[asyncio.Task[None]] = []
        self.sent = 0
        self.closed = False

    async def open(self) -> None:
        await self.queue.put(Outcome(RawMessage("input", "stale", {}), "completed"))

    async def publish(self, image: bytes, name: str, request_id: str) -> str:
        assert image
        assert name
        assert request_id
        self.sent += 1
        entry_id = str(self.sent)
        if not self.drop:
            self.tasks.append(asyncio.create_task(self._emit(entry_id)))
        return entry_id

    async def _emit(self, entry_id: str) -> None:
        await asyncio.sleep(self.delay)
        await self.queue.put(
            Outcome(
                RawMessage("input", entry_id, {}),
                "error" if self.fail else "completed",
                (ModelResult("model", "1", "detection"),),
                reason="inference failed" if self.fail else None,
            ),
        )

    async def receive(self) -> list[Outcome]:
        return [await self.queue.get()]

    async def close(self) -> None:
        self.closed = True
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


class OutcomeTransport(EchoTransport):
    def __init__(self, outcome: Outcome) -> None:
        super().__init__()
        self.outcome = outcome

    async def _emit(self, entry_id: str) -> None:
        await self.queue.put(replace(self.outcome, source=RawMessage("input", entry_id, {})))


def config(**updates: object) -> PerformanceConfig:
    return PerformanceConfig.model_validate(
        {
            "input_stream": "input",
            "model_name": "model",
            "offered_rate_fps": 200,
            "warmup_s": 0,
            "duration_s": 0.05,
            "repetitions": 1,
            "drain_timeout_s": 0.1,
            "sample_interval_s": 0.005,
            "backlog_growth_limit_per_s": 1000,
            **updates,
        },
    )


@pytest.fixture
def images(tmp_path: Path) -> Path:
    Image.new("RGB", (20, 16)).save(tmp_path / "1.jpg")
    Image.new("RGB", (8, 16)).save(tmp_path / "2.jpg")
    return tmp_path


async def test_sustained_accounts_every_offer_and_ignores_stale_output(images: Path) -> None:
    transport = EchoTransport(delay=0.001)
    result = await run_performance_benchmark(config(), images, transport=transport)
    phase = result.repetitions[0]
    assert phase.offered == phase.submitted == phase.succeeded == 10
    assert phase.failed == phase.missing == phase.unsubmitted == 0
    assert phase.ignored_results == 1
    assert phase.p99_latency_ms is not None
    assert phase.p99_latency_ms >= phase.p50_latency_ms
    assert phase.throughput_fps <= phase.offered / phase.duration_s
    assert result.sustainable
    assert len(result.corpus_sha256) == 2
    assert transport.closed


async def test_overload_counts_unsubmitted_and_missing_without_hanging(images: Path) -> None:
    transport = EchoTransport(drop=True)
    result = await run_performance_benchmark(
        config(max_outstanding=2, drain_timeout_s=0.01), images, transport=transport
    )
    phase = result.repetitions[0]
    assert phase.offered == 10
    assert phase.submitted == phase.missing == 2
    assert phase.unsubmitted == 8
    assert not result.sustainable
    assert phase.p99_latency_ms is None
    assert transport.closed


async def test_failed_outcomes_do_not_become_successful_samples(images: Path) -> None:
    result = await run_performance_benchmark(config(), images, transport=EchoTransport(fail=True))
    phase = result.repetitions[0]
    assert phase.failed == phase.offered
    assert phase.succeeded == 0
    assert phase.p99_latency_ms is None
    assert not result.sustainable


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param(
            Outcome(
                RawMessage("input", "replaced", {}),
                "partial",
                (ModelResult("model", "1", "detection"), ModelResult("other", "1", "detection", error="failed")),
            ),
            id="partial-other-model-failed",
        ),
        pytest.param(
            Outcome(
                RawMessage("input", "replaced", {}),
                "completed",
                (ModelResult("model", "1", "detection"), ModelResult("other", "1", "detection", error="failed")),
            ),
            id="completed-other-model-failed",
        ),
        pytest.param(
            Outcome(
                RawMessage("input", "replaced", {}),
                "completed",
                (ModelResult("model", "1", "detection"), ModelResult("model", "1", "detection")),
            ),
            id="duplicate-expected-model",
        ),
        pytest.param(
            Outcome(
                RawMessage("input", "replaced", {}),
                "completed",
                (ModelResult("model", "1", "detection", error=""),),
            ),
            id="completed-expected-model-empty-error",
        ),
        pytest.param(
            Outcome(
                RawMessage("input", "replaced", {}),
                "completed",
                (ModelResult("model", "1", "detection"), ModelResult("other", "1", "detection", error="")),
            ),
            id="completed-other-model-empty-error",
        ),
    ],
)
async def test_only_unambiguous_whole_image_success_counts(images: Path, outcome: Outcome) -> None:
    result = await run_performance_benchmark(config(), images, transport=OutcomeTransport(outcome))
    phase = result.repetitions[0]
    assert phase.failed == phase.submitted == phase.offered
    assert phase.succeeded == phase.missing == phase.unsubmitted == 0
    assert phase.p99_latency_ms is None
    assert not result.sustainable


async def test_completed_multiple_distinct_models_count_as_whole_image_success(images: Path) -> None:
    outcome = Outcome(
        RawMessage("input", "replaced", {}),
        "completed",
        (ModelResult("model", "1", "detection"), ModelResult("other", "1", "detection")),
    )
    result = await run_performance_benchmark(config(), images, transport=OutcomeTransport(outcome))
    phase = result.repetitions[0]
    assert phase.succeeded == phase.offered
    assert phase.failed == phase.missing == phase.unsubmitted == 0
    assert result.sustainable


async def test_capacity_wait_is_included_in_scheduled_latency(images: Path) -> None:
    result = await run_performance_benchmark(
        config(max_outstanding=1, p99_limit_ms=20, drain_timeout_s=1),
        images,
        transport=EchoTransport(delay=0.015),
    )
    phase = result.repetitions[0]
    assert phase.succeeded == phase.offered
    assert phase.p99_latency_ms is not None
    assert phase.p99_latency_ms > 50
    assert not result.sustainable


async def test_warmup_is_drained_and_excluded_from_measurements(images: Path) -> None:
    transport = EchoTransport(delay=0.005)
    result = await run_performance_benchmark(config(warmup_s=0.02), images, transport=transport)
    assert result.warmup is not None
    assert result.warmup.succeeded == 4
    assert result.repetitions[0].succeeded == 10
    assert transport.sent == 14


async def test_cancellation_closes_owned_connections(images: Path) -> None:
    transport = EchoTransport(drop=True)
    task = asyncio.create_task(run_performance_benchmark(config(duration_s=10), images, transport=transport))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert transport.closed


async def test_missing_resource_observation_fails_requested_budget(images: Path) -> None:
    result = await run_performance_benchmark(config(max_cpu_rss_bytes=1024), images, transport=EchoTransport())
    assert not result.sustainable
    assert any("rss_bytes" in reason for reason in result.repetitions[0].rejection_reasons)


def test_configuration_rejects_nonfinite_and_unbounded_samples() -> None:
    with pytest.raises(ValidationError):
        config(offered_rate_fps=float("inf"))
    with pytest.raises(ValidationError):
        config(offered_rate_fps=1000, max_samples=2)


async def test_observer_preserves_nested_server_stats_and_enforces_budget(images: Path) -> None:
    async def observe() -> dict[str, JsonValue]:
        return {"rss_bytes": 2048, "gpu_memory_bytes": 4096, "triton": {"batch_stats": [{"batch_size": 4}]}}

    result = await run_performance_benchmark(
        config(max_cpu_rss_bytes=1024),
        images,
        transport=EchoTransport(),
        observer=observe,
    )
    phase = result.repetitions[0]
    assert phase.observation_end["triton"] == {"batch_stats": [{"batch_size": 4}]}
    assert phase.resource_peaks["gpu_memory_bytes"] == 4096
    assert not result.sustainable
    assert "triton" in result.model_dump_json()


async def test_requested_memory_budget_passes_only_with_observed_evidence(images: Path) -> None:
    async def observe() -> dict[str, JsonValue]:
        return {"rss_bytes": 2048, "gpu_memory_bytes": 4096}

    result = await run_performance_benchmark(
        config(max_cpu_rss_bytes=2048, max_gpu_memory_bytes=4096),
        images,
        transport=EchoTransport(),
        observer=observe,
    )
    assert result.sustainable


async def test_corpus_selection_is_sorted_and_bounded(images: Path) -> None:
    result = await run_performance_benchmark(config(max_images=1), images, transport=EchoTransport())
    assert list(result.corpus_sha256) == ["1.jpg"]


async def test_corrupt_images_rejected_before_opening_connections(images: Path) -> None:
    (images / "0.jpg").write_bytes(b"corrupt")
    transport = EchoTransport()
    with pytest.raises(UnidentifiedImageError, match="cannot identify image"):
        await run_performance_benchmark(config(), images, transport=transport)
    assert transport.sent == 0


def test_yaml_rejects_unknown_configuration_keys(tmp_path: Path) -> None:
    path = tmp_path / "performance.yaml"
    path.write_text("offered_rate_fps: 30\nclient_batch_size: 8\n")
    with pytest.raises(ValidationError, match="client_batch_size"):
        load_performance_config(path)


def test_cli_uses_yaml_and_explicit_connection_overrides(images: Path) -> None:
    path = images / "performance.yaml"
    path.write_text("redis_url: redis://configured:6379\ninput_stream: configured_input\noffered_rate_fps: 12\n")
    output = images / "results.json"
    result = asyncio.run(run_performance_benchmark(config(), images, transport=EchoTransport()))
    parser = argparse.ArgumentParser()
    benchmark.build_parser(parser.add_subparsers())
    args = parser.parse_args(
        [
            "benchmark",
            "--pipeline",
            "--performance-config",
            str(path),
            "--image-dir",
            str(images),
            "--model",
            "chosen",
            "--input-stream",
            "override_input",
            "--output",
            str(output),
        ]
    )
    with patch(
        "triton_deploy_tools.benchmarks.performance.run_performance_benchmark", new=AsyncMock(return_value=result)
    ) as run:
        benchmark.run(args)
    called = run.call_args.args[0]
    assert called.redis_url == "redis://configured:6379"
    assert called.input_stream == "override_input"
    assert called.model_name == "chosen"
    assert called.offered_rate_fps == 12
    assert json.loads(output.read_text())["sustainable"]


async def test_redis_transport_uses_separate_connections_and_private_cursor() -> None:
    producer = AsyncMock()
    collector = AsyncMock()
    producer.xadd.return_value = b"2-0"
    collector.xrevrange.return_value = [(b"8-0", {})]
    collector.xread.return_value = [
        (b"output", [(b"9-0", {b"data": encode_outcome(Outcome(RawMessage("input", "2-0", {}), "completed"))})]),
    ]
    redis = MagicMock()
    redis.Redis.from_url.side_effect = [producer, collector]
    with patch("triton_deploy_tools.benchmarks.performance_io.sdk", return_value=redis):
        transport = RedisPerformanceTransport(config())
    await transport.open()
    assert await transport.publish(b"jpeg", "one.jpg", "request") == "2-0"
    outcomes = await transport.receive()
    assert outcomes[0].source.entry_id == "2-0"
    assert collector.xread.call_args.args[0] == {"detection_results": "8-0"}
    await transport.receive()
    assert collector.xread.call_args.args[0] == {"detection_results": "9-0"}
    assert producer.xadd.call_args.args[1][b"image_bytes"] == b"jpeg"
    await transport.close()
    producer.aclose.assert_awaited_once()
    collector.aclose.assert_awaited_once()


async def test_invalid_output_raises_and_closes_both_redis_connections() -> None:
    producer = AsyncMock()
    collector = AsyncMock()
    collector.xrevrange.return_value = []
    collector.xread.return_value = [(b"output", [(b"1-0", {})])]
    redis = MagicMock()
    redis.Redis.from_url.side_effect = [producer, collector]
    with patch("triton_deploy_tools.benchmarks.performance_io.sdk", return_value=redis):
        transport = RedisPerformanceTransport(config())
    try:
        await transport.open()
        with pytest.raises(TypeError, match="MessagePack"):
            await transport.receive()
    finally:
        await transport.close()
    producer.aclose.assert_awaited_once()
    collector.aclose.assert_awaited_once()
