"""Source identity and completion regressions from independent tools review."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from triton_connector.api import encode_outcome
from triton_contracts.events import ModelResult, Outcome, RawMessage
from triton_deploy_tools.benchmarks.pipeline_benchmark import _collect_with_timestamps
from triton_deploy_tools.testing.e2e_test import ConnectorE2ETestHarness, E2ETestConfig


def _entry(stream: str, source_id: str, model: str = "requested") -> tuple[bytes, dict[bytes, bytes]]:
    outcome = Outcome(
        RawMessage(stream, source_id, {b"image_name": f"{source_id}.jpg".encode()}),
        "completed",
        (ModelResult(model, "", "detection"),),
    )
    return b"output-0", {b"data": encode_outcome(outcome)}


def test_full_e2e_requires_submitted_stream_ids_and_requested_model(tmp_path: Path) -> None:
    (tmp_path / "first.jpg").write_bytes(b"image")
    (tmp_path / "second.jpg").write_bytes(b"image")
    with patch("redis.Redis.from_url") as connect:
        harness = ConnectorE2ETestHarness(E2ETestConfig(input_stream="images", model_name="requested"))
        connect.return_value.xreadgroup.side_effect = [
            [
                (
                    b"out",
                    [
                        _entry("foreign", "new-0"),
                        _entry("images", "old-0"),
                        _entry("images", "new-0", "wrong"),
                        _entry("images", "new-0"),
                        _entry("images", "new-0"),
                    ],
                )
            ],
            [(b"out", [_entry("images", "next-0")])],
        ]
        with patch.object(harness, "push_test_images", return_value=["new-0", "next-0"]):
            result = harness.run_through_connector(tmp_path)
    assert [image.image_path for image in result.results] == ["new-0.jpg", "next-0.jpg"]


def test_full_e2e_raises_when_submitted_set_is_incomplete(tmp_path: Path) -> None:
    (tmp_path / "image.jpg").write_bytes(b"image")
    with patch("redis.Redis.from_url") as connect:
        connect.return_value.xreadgroup.return_value = []
        harness = ConnectorE2ETestHarness(E2ETestConfig(timeout_s=0.5))
        with (
            patch.object(harness, "push_test_images", return_value=["new-0"]),
            patch("triton_deploy_tools.testing.e2e_test.time.monotonic", side_effect=[0.0, 1.0]),
            pytest.raises(TimeoutError, match="Incomplete E2E"),
        ):
            harness.run_through_connector(tmp_path)


def test_pipeline_benchmark_filters_stream_model_and_duplicate_identity() -> None:
    client = MagicMock()
    client.xreadgroup.side_effect = [
        [(b"out", [_entry("foreign", "123-0"), _entry("images", "123-0", "wrong")])],
        [(b"out", [_entry("images", "123-0"), _entry("images", "123-0")])],
    ]
    with patch("triton_deploy_tools.benchmarks.pipeline_benchmark.time.monotonic", side_effect=[0, 0.1, 0.2, 1]):
        result = _collect_with_timestamps(
            client,
            "out",
            "bench",
            1,
            10,
            expected_ids={"123-0"},
            expected_input_stream="images",
            expected_model="requested",
        )
    assert result == {"123-0": 1}


def test_pipeline_benchmark_measures_requested_success_in_combined_partial_outcome() -> None:
    outcome = Outcome(
        RawMessage("images", "123-0", {}),
        "partial",
        (ModelResult("requested", "", "detection"), ModelResult("other", "", "classification", error="failed")),
    )
    client = MagicMock()
    client.xreadgroup.return_value = [(b"out", [(b"output-0", {b"data": encode_outcome(outcome)})])]
    with patch("triton_deploy_tools.benchmarks.pipeline_benchmark.time.monotonic", side_effect=[0, 0.1, 1]):
        result = _collect_with_timestamps(
            client,
            "out",
            "bench",
            1,
            10,
            expected_ids={"123-0"},
            expected_input_stream="images",
            expected_model="requested",
        )
    assert result == {"123-0": 1}
