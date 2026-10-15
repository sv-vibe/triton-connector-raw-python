"""Shared fixtures for triton_deploy_tools tests."""

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest


@pytest.fixture
def coco_image_dir() -> Path:
    """Return path to COCO dataset images; skip test if unavailable."""
    candidates = [
        Path("datasets/coco8/images/val"),
        Path("datasets/coco8/images/train"),
        Path.home() / "datasets" / "coco8" / "images" / "val",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate
    pytest.skip("COCO image directory not found")


@pytest.fixture
def triton_client() -> Any:  # noqa: ANN401 - opaque optional vendor SDK boundary
    """Return a connected Triton gRPC client; skip test if Triton is down."""
    try:
        import tritonclient.grpc as grpcclient  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

        url = os.environ.get("TRITON_DEPLOY_TEST_GRPC_URL")
        if not url:
            pytest.skip("Set TRITON_DEPLOY_TEST_GRPC_URL for task-owned Triton")
        client: Any = grpcclient.InferenceServerClient(url=url)
        if not client.is_server_live():
            pytest.skip("Triton server is not live")
    except Exception:  # noqa: BLE001
        pytest.skip("Cannot connect to Triton server")
    else:
        return client


@pytest.fixture
def redis_client() -> Any:  # noqa: ANN401 - opaque optional vendor SDK boundary
    """Return a connected Redis client; skip test if Redis is down."""
    try:
        import redis  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

        url = os.environ.get("TRITON_DEPLOY_TEST_REDIS_URL")
        if not url:
            pytest.skip("Set TRITON_DEPLOY_TEST_REDIS_URL for task-owned Redis")
        client: Any = redis.Redis.from_url(url, decode_responses=False)
        client.ping()
    except Exception:  # noqa: BLE001
        pytest.skip("Cannot connect to Redis server")
    else:
        return client


@pytest.fixture
def test_images_dir(tmp_path: Path) -> Path:
    """Supply deterministic portable images without user-machine fixtures."""
    rng = np.random.default_rng(42)
    for index, shape in enumerate([(480, 640, 3), (512, 320, 3), (224, 224, 3)]):
        image = rng.integers(0, 256, shape, dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / f"test_{index}.jpg"), image)
    return tmp_path


@pytest.fixture(autouse=True)
def explicit_integration_opt_in(request: pytest.FixtureRequest) -> None:
    """Never contact pre-existing services from migrated integration tests."""
    if request.node.get_closest_marker("integration") and os.environ.get("TRITON_DEPLOY_TEST_SERVICES") != "1":
        pytest.skip("Set TRITON_DEPLOY_TEST_SERVICES=1 only for task-owned services")
