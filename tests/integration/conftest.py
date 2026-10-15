"""Owned temporary Redis servers shared by transport and full GPU pipeline checks."""

import asyncio
import os
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError


@pytest.fixture
async def redis_client(tmp_path: Path) -> AsyncIterator[Redis]:
    executable = os.environ.get("REDIS_SERVER") or shutil.which("redis-server")
    if executable is None:
        pytest.skip("REDIS_SERVER or redis-server executable required")
    socket_path = tmp_path / "redis.sock"
    process = await asyncio.create_subprocess_exec(  # task-owned Redis executable and fixed arguments
        executable,
        "--port",
        "0",
        "--unixsocket",
        str(socket_path),
        "--save",
        "",
        "--appendonly",
        "no",
        "--dir",
        str(tmp_path),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    client = Redis(unix_socket_path=str(socket_path), decode_responses=False)
    try:
        for _ in range(100):
            try:
                await client.ping()
                break
            except RedisConnectionError:
                if process.returncode is not None:
                    pytest.fail(f"Redis exited: {(await process.communicate())[1]!r}")
                await asyncio.sleep(0.02)
        else:
            pytest.fail("task-owned Redis did not become ready")
        yield client
    finally:
        await client.aclose()
        process.terminate()
        await asyncio.wait_for(process.wait(), timeout=5)
