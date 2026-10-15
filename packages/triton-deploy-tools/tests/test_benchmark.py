"""Tests for benchmark engine."""

import json
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np
import pytest
from triton_deploy_tools._algorithms.detection.postprocessing import YoloPostprocessor
from triton_deploy_tools._algorithms.detection.preprocessing import LetterBoxPreprocessor
from triton_deploy_tools.benchmarks.benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkSuite,
    run_benchmark,
)
from triton_deploy_tools.benchmarks.stats import compute_statistics


class TestBenchmarkConfig:
    def test_invalid_conf_threshold(self) -> None:
        with pytest.raises(Exception):  # noqa: B017, PT011
            BenchmarkConfig(model_name="yolo11s", conf_threshold=1.5)


class TestBenchmarkSuite:
    def _make_result(self, model_name: str = "yolo11s") -> BenchmarkResult:
        config = BenchmarkConfig(model_name=model_name)
        return BenchmarkResult(
            config=config,
            total_time_s=10.0,
            avg_latency_ms=100.0,
            throughput_fps=10.0,
            p50_latency_ms=95.0,
            p95_latency_ms=150.0,
            p99_latency_ms=200.0,
            num_images=100,
        )

    def test_to_json(self) -> None:
        suite = BenchmarkSuite(results=[self._make_result()])

        json_str = suite.to_json()
        parsed = json.loads(json_str)

        assert len(parsed["results"]) == 1
        assert "timestamp" in parsed
        assert "python_version" in parsed
        assert "platform_info" in parsed

    def test_to_csv(self, tmp_path: Path) -> None:
        suite = BenchmarkSuite(
            results=[
                self._make_result("yolo11s"),
                self._make_result("yolo26s"),
            ],
        )

        csv_path = tmp_path / "results.csv"
        suite.to_csv(csv_path)

        assert csv_path.exists()
        lines = csv_path.read_text().strip().split("\n")
        assert len(lines) == 3

    def test_to_csv_empty(self, tmp_path: Path) -> None:
        suite = BenchmarkSuite(results=[])

        csv_path = tmp_path / "results.csv"
        suite.to_csv(csv_path)

        assert not csv_path.exists()

    def test_json_roundtrip(self) -> None:
        suite = BenchmarkSuite(results=[self._make_result()])

        json_str = suite.to_json()
        restored = BenchmarkSuite.model_validate_json(json_str)

        assert len(restored.results) == 1
        assert restored.results[0].config.model_name == "yolo11s"
        assert restored.results[0].avg_latency_ms == pytest.approx(100.0)


class TestComputeStatistics:
    def test_basic_statistics(self) -> None:
        latencies = [10.0, 20.0, 30.0, 40.0, 50.0]

        total_s, avg_ms, throughput, p50, _p95, _p99 = compute_statistics(latencies)

        assert total_s == pytest.approx(0.15)
        assert avg_ms == pytest.approx(30.0)
        assert throughput == pytest.approx(5 / 0.15)
        assert p50 == pytest.approx(30.0)

    def test_single_value(self) -> None:
        latencies = [42.0]

        _total_s, avg_ms, _throughput, p50, p95, p99 = compute_statistics(latencies)

        assert avg_ms == pytest.approx(42.0)
        assert p50 == pytest.approx(42.0)
        assert p95 == pytest.approx(42.0)
        assert p99 == pytest.approx(42.0)


class TestRunBenchmark:
    @patch("triton_deploy_tools.benchmarks.benchmark.load_image")
    @patch("triton_deploy_tools.benchmarks.benchmark.TritonInferenceClient")
    def test_runs_benchmark_with_warmup(
        self,
        mock_client_cls: MagicMock,
        mock_load_image: MagicMock,
        tmp_path: Path,
    ) -> None:
        for i in range(5):
            (tmp_path / f"img{i}.jpg").write_bytes(b"fake")

        fake_image = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_load_image.return_value = fake_image

        mock_client = MagicMock()
        mock_client.infer_raw.return_value = {
            "output0": np.zeros((1, 84, 8400), dtype=np.float32),
        }
        mock_client_cls.return_value = mock_client

        config = BenchmarkConfig(
            model_name="yolo11s",
            num_images=5,
            warmup_runs=2,
        )

        result = run_benchmark(config, tmp_path)

        assert isinstance(result, BenchmarkResult)
        assert result.num_images == 5
        assert result.total_time_s > 0
        assert result.avg_latency_ms > 0
        assert result.throughput_fps > 0
        assert mock_client.infer_raw.call_count == 5 + 2

    @patch("triton_deploy_tools.benchmarks.benchmark.load_image")
    @patch("triton_deploy_tools.benchmarks.benchmark.TritonInferenceClient")
    def test_no_warmup(
        self,
        mock_client_cls: MagicMock,
        mock_load_image: MagicMock,
        tmp_path: Path,
    ) -> None:
        for i in range(3):
            (tmp_path / f"img{i}.jpg").write_bytes(b"fake")

        fake_image = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_load_image.return_value = fake_image

        mock_client = MagicMock()
        mock_client.infer_raw.return_value = {
            "output0": np.zeros((1, 84, 8400), dtype=np.float32),
        }
        mock_client_cls.return_value = mock_client

        config = BenchmarkConfig(
            model_name="yolo11s",
            num_images=3,
            warmup_runs=0,
        )

        result = run_benchmark(config, tmp_path)

        assert result.num_images == 3
        assert mock_client.infer_raw.call_count == 3

    def test_raises_on_empty_directory(self, tmp_path: Path) -> None:
        config = BenchmarkConfig(model_name="yolo11s")

        with pytest.raises(FileNotFoundError, match="No image files found"):
            run_benchmark(config, tmp_path)


@pytest.mark.parametrize("backend", ["onnx", "tensorrt"])
def test_dali_benchmark_uses_encoded_worker_contract_for_warmup_and_measurement(tmp_path: Path, backend: str) -> None:
    encoded = cv2.imencode(".jpg", np.zeros((100, 200, 3), dtype=np.uint8))[1].tobytes()
    (tmp_path / "image.jpg").write_bytes(encoded)
    with (
        patch("triton_deploy_tools.benchmarks.benchmark.TritonInferenceClient") as create_client,
        patch(
            "triton_deploy_tools.benchmarks.benchmark.LetterBoxPreprocessor", wraps=LetterBoxPreprocessor
        ) as preprocess,
        patch("triton_deploy_tools.benchmarks.benchmark.YoloPostprocessor", wraps=YoloPostprocessor) as postprocess,
    ):
        create_client.return_value.infer_raw.return_value = {"output0": np.zeros((1, 84, 8400), dtype=np.float32)}
        config = BenchmarkConfig(model_name="detector_worker", backend=backend, preprocess_mode="dali", warmup_runs=2)
        result = run_benchmark(config, tmp_path)
    assert result.num_images == 1
    assert create_client.return_value.infer_dali.call_args_list == [call("detector_worker", encoded)] * 3
    create_client.return_value.infer_raw.assert_not_called()
    preprocess.assert_not_called()
    postprocess.assert_not_called()


def test_direct_benchmark_cli_forwards_dali_selection(tmp_path: Path) -> None:
    import argparse  # noqa: PLC0415 - CLI fixture.

    from triton_deploy_tools.cli.benchmark import _run_triton_benchmark  # noqa: PLC0415 - CLI boundary.

    args = argparse.Namespace(
        image_dir=tmp_path,
        model="detector_worker",
        backend="onnx",
        triton_url="localhost:8001",
        target_size=640,
        num_images=1,
        warmup_runs=0,
        end2end=False,
        output=None,
        repository_root=None,
        min_images=0,
        preprocess_mode=["dali"],
    )
    result = BenchmarkResult(
        config=BenchmarkConfig(model_name="detector_worker"),
        total_time_s=1,
        avg_latency_ms=1,
        throughput_fps=1,
        p50_latency_ms=1,
        p95_latency_ms=1,
        p99_latency_ms=1,
        num_images=1,
    )
    with patch("triton_deploy_tools.benchmarks.benchmark.run_benchmark", return_value=result) as run:
        _run_triton_benchmark(args)
    assert run.call_args.args[0].preprocess_mode == "dali"
