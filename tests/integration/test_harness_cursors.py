"""Overlapping test and benchmark readers each see new results without consuming a shared group."""

from contextlib import closing
from pathlib import Path

import pytest
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from triton_connector.api import encode_outcome
from triton_contracts.events import ModelResult, Outcome, RawMessage
from triton_deploy_tools.benchmarks.pipeline_benchmark import _collect_with_timestamps
from triton_deploy_tools.testing.e2e_test import ConnectorE2ETestHarness, E2ETestConfig, output_tail

pytestmark = pytest.mark.integration


async def test_overlapping_harness_and_benchmark(redis_client: AsyncRedis, tmp_path: Path) -> None:
    url = f"unix://{redis_client.connection_pool.connection_kwargs['path']}"
    config = E2ETestConfig(redis_url=url, input_stream="in", output_stream="out", model_name="sample", timeout_s=1)
    image = tmp_path / "example.jpg"
    image.write_bytes(b"example")
    with closing(Redis.from_url(url)) as client:
        client.xadd("out", {b"old": b"unrelated historical traffic"})
        client.xgroup_create("out", "external", id="$")
        with closing(ConnectorE2ETestHarness(config)) as first, closing(ConnectorE2ETestHarness(config)) as second:
            bench_cursor = output_tail(client, "out")
            bench_id = client.xadd("in", {"image_name": "bench.jpg"}).decode()
            (first_id,) = first.push_test_images([image])
            (second_id,) = second.push_test_images([image])
            for source_id in (second_id, bench_id, first_id):
                outcome = Outcome(
                    RawMessage("in", source_id, {}), "completed", (ModelResult("sample", "", "detection"),)
                )
                client.xadd("out", {b"data": encode_outcome(outcome)})
            assert second.collect_results(1, expected_ids={second_id})[0].image_path == second_id
            assert set(
                _collect_with_timestamps(
                    client,
                    "out",
                    bench_cursor,
                    1,
                    1,
                    expected_input_stream="in",
                    expected_model="sample",
                    expected_ids={bench_id},
                )
            ) == {bench_id}
            assert first.collect_results(1, expected_ids={first_id})[0].image_path == first_id
        assert len(client.xreadgroup("external", "other", {"out": ">"})[0][1]) == 3


@pytest.mark.parametrize(("extra", "expected"), [(["--count", "1"], 1), ([], 2)])
async def test_populate_only_cli_exits_after_readback(
    redis_client: AsyncRedis, tmp_path: Path, extra: list[str], expected: int
) -> None:
    import asyncio  # noqa: PLC0415 - run the installed CLI inside the isolated Redis fixture.
    import sys  # noqa: PLC0415

    url = f"unix://{redis_client.connection_pool.connection_kwargs['path']}"
    for name in ("b.jpg", "a.png"):
        (tmp_path / name).write_bytes(b"image")
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "triton_deploy_tools",
        "e2e-test",
        "--image-dir",
        str(tmp_path),
        "--model",
        "test",
        "--redis-url",
        url,
        "--populate-only",
        "--verify",
        *extra,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        async with asyncio.timeout(10):
            stdout, _ = await process.communicate()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert process.returncode == 0, stdout
    assert b"Verification passed" in stdout
    assert await redis_client.xlen("camera_images") == expected
