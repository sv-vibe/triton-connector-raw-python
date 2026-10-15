"""Real isolated Redis verifies the sustained runner against the composed worker."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from PIL import Image
from redis.asyncio import Redis
from triton_connector.bootstrap.composition import run_application
from triton_connector.bootstrap.config import AppSettings
from triton_deploy_tools.benchmarks.performance import PerformanceConfig, run_performance_benchmark

pytestmark = pytest.mark.integration


async def test_sustained_real_redis_correlates_single_image_worker_outcomes(
    redis_client: Redis, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = Mock()
    endpoint.get_model_metadata = AsyncMock(
        return_value={
            "name": "served",
            "versions": ["1"],
            "inputs": [{"name": "INPUT_IMAGE", "datatype": "UINT8", "shape": [-1]}],
            "outputs": [{"name": "OUTPUT_DETECTIONS", "datatype": "FP32", "shape": [-1, 6]}],
        }
    )
    endpoint.get_model_config = AsyncMock(return_value={"config": {"max_batch_size": 0}})
    endpoint.get_inference_statistics = AsyncMock(return_value={"model_stats": []})
    endpoint.close = AsyncMock()
    response = Mock()
    response.get_response.return_value = {"model_name": "served", "model_version": "1"}
    response.as_numpy.return_value = np.array([[1, 2, 3, 4, 0.9, 0]], dtype=np.float32)
    endpoint.infer = AsyncMock(return_value=response)
    monkeypatch.setattr("triton_connector.adapters.triton.create_grpc_client", lambda _: endpoint)
    socket_path = redis_client.connection_pool.connection_kwargs["path"]
    settings = AppSettings.model_validate(
        {
            "redis_url": f"unix://{socket_path}",
            "models": {"detector": {"name": "served", "endpoint": "fake:8001"}},
            "routing": {"default_targets": ["detector"]},
            "worker": {"read_block_ms": 10, "state_block_ms": 10, "drain_timeout_s": 2},
        }
    )
    images = tmp_path / "images"
    images.mkdir()
    for index in range(3):
        Image.new("RGB", (11 + index, 21), color=(index, 100, 200)).save(images / f"{index}.jpg")
    stop = asyncio.Event()
    worker = asyncio.create_task(run_application(settings, install_signal_handlers=False, stop=stop))
    try:
        result = await run_performance_benchmark(
            PerformanceConfig(
                redis_url=f"unix://{socket_path}",
                input_stream="images",
                output_stream="predictions",
                model_name="served",
                warmup_s=0.1,
                duration_s=0.25,
                repetitions=2,
                offered_rate_fps=40,
                sample_interval_s=0.05,
                backlog_growth_limit_per_s=10,
            ),
            images,
        )
        assert result.sustainable
        assert result.warmup is not None
        assert result.warmup.succeeded == 4
        assert all(phase.offered == phase.succeeded == 10 for phase in result.repetitions)
        assert all(phase.failed == phase.missing == phase.unsubmitted == 0 for phase in result.repetitions)
        assert len(result.corpus_sha256) == 3
        assert endpoint.infer.await_count == 24
        assert (await redis_client.xpending("images", settings.group))["pending"] == 0
    finally:
        stop.set()
        await asyncio.wait_for(worker, timeout=5)
