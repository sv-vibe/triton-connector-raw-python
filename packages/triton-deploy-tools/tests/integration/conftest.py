"""Fixtures for Triton config validation integration tests."""

import os
from pathlib import Path

import pytest
import tritonclient.grpc as grpcclient


@pytest.fixture(scope="session")
def triton_grpc_url() -> str:
    url = os.environ.get("TRITON_DEPLOY_TEST_GRPC_URL")
    if not url:
        pytest.skip("Set TRITON_DEPLOY_TEST_GRPC_URL for task-owned Triton")
    return url


@pytest.fixture(scope="session")
def model_repository_path() -> Path:
    from pathlib import Path  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

    configured = os.environ.get("TRITON_DEPLOY_TEST_REPOSITORY")
    if not configured:
        pytest.skip("Set TRITON_DEPLOY_TEST_REPOSITORY for a task-owned repository")
    repo = Path(configured)
    if not repo.is_dir():
        pytest.skip("model_repository not found")
    return repo


@pytest.fixture(scope="session")
def triton_grpc_client(triton_grpc_url: str) -> grpcclient.InferenceServerClient:
    import tritonclient.grpc as grpcclient  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

    client = grpcclient.InferenceServerClient(url=triton_grpc_url)
    try:
        if not client.is_server_ready():
            pytest.skip("Triton server not available")
    except Exception:  # noqa: BLE001
        pytest.skip("Triton server not reachable")
    return client
