"""Pipeline benchmarks correlate real outcomes instead of counting arbitrary output."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from triton_connector.api import encode_outcome
from triton_contracts.events import ModelResult, Outcome, RawMessage
from triton_deploy_tools.benchmarks.pipeline_benchmark import _collect_with_timestamps


def test_collection_retains_source_ids_for_per_request_latency() -> None:
    outcome = Outcome(RawMessage("images", "123-0", {}), "completed", (ModelResult("sample", "", "detection"),))
    client = MagicMock()
    client.xreadgroup.return_value = [(b"out", [(b"456-0", {b"data": encode_outcome(outcome)})])]
    with patch("triton_deploy_tools.benchmarks.pipeline_benchmark.time.monotonic", side_effect=[0.0, 0.1, 1.0]):
        collected = _collect_with_timestamps(
            client,
            "out",
            "bench",
            1,
            10,
            expected_ids={"123-0"},
            expected_input_stream="images",
            expected_model="sample",
        )
    assert collected == {"123-0": 1.0}


def test_failed_outcome_is_not_a_successful_benchmark_sample() -> None:
    outcome = Outcome(RawMessage("images", "123-0", {}), "error", reason="model unavailable")
    client = MagicMock()
    client.xreadgroup.return_value = [(b"out", [(b"456-0", {b"data": encode_outcome(outcome)})])]
    with pytest.raises(ValueError, match="model unavailable"):
        _collect_with_timestamps(
            client,
            "out",
            "bench",
            1,
            10,
            expected_ids={"123-0"},
            expected_input_stream="images",
            expected_model="sample",
        )


def test_benchmark_uses_real_latencies_and_wall_clock_throughput(tmp_path: Path) -> None:
    from triton_deploy_tools.benchmarks.pipeline_benchmark import (  # noqa: PLC0415 - benchmark entry points.
        PipelineBenchmarkConfig,
        run_pipeline_benchmark,
    )
    from triton_deploy_tools.testing.stream_writer import PopulateResult  # noqa: PLC0415 - stream receipt fixture.

    (tmp_path / "a.jpg").write_bytes(b"a")
    (tmp_path / "b.jpg").write_bytes(b"b")
    pushed = PopulateResult(count=2, message_ids=["1-0", "2-0"], push_times={"1-0": 0.0, "2-0": 0.25})
    prefix = "triton_deploy_tools.benchmarks.pipeline_benchmark"
    with (
        patch(f"{prefix}.redis_connection") as connect,
        patch(f"{prefix}._push_images", return_value=pushed),
        patch(f"{prefix}._collect_with_timestamps", return_value={"1-0": 1.0, "2-0": 1.75}),
        patch(f"{prefix}.time.monotonic", side_effect=[0.0, 2.0]),
    ):
        result = run_pipeline_benchmark(PipelineBenchmarkConfig(warmup_runs=0, num_iterations=1), tmp_path)
    assert result.avg_latency_ms == 1250
    assert result.p95_latency_ms == pytest.approx(1475)
    assert result.throughput_fps == 1
    assert result.total_time_s == 2
    connect.return_value.close.assert_called_once()
