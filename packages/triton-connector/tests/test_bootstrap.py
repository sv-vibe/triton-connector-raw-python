"""Composition, plugin dispatch and CLI contract checks."""

import asyncio
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from triton_connector.adapters.events import OutcomeCodec
from triton_connector.adapters.metrics import MetricsPublisher
from triton_connector.application.worker import Worker
from triton_connector.bootstrap.cli import main
from triton_connector.bootstrap.composition import build_extensions, supervise
from triton_connector.bootstrap.config import AppSettings
from triton_contracts.events import ModelTarget, Outcome, RawMessage, RoutingSnapshot


def test_alias_routing_and_default_adapter() -> None:
    settings = AppSettings.model_validate(
        {
            "models": {"detector": {"name": "served_model", "version": "2"}},
            "routing": {"default_targets": ["detector"]},
        }
    )
    extensions = build_extensions(settings)
    event = extensions.event_adapter.decode(RawMessage("images", "1-0", {b"image_bytes": b"jpeg"}))
    assert extensions.router.route(event, RoutingSnapshot({}, {})) == (ModelTarget("detector", "2"),)


def test_custom_kind_requires_decoder_before_clients_open() -> None:
    settings = AppSettings.model_validate({"models": {"m": {"name": "m", "kind": "segmentation"}}})
    with pytest.raises(ValueError, match="prediction decoder"):
        build_extensions(settings)


async def test_metrics_failure_cancels_and_joins_worker() -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def worker_run() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def metrics_run(stop: asyncio.Event) -> None:
        del stop
        await started.wait()
        raise ValueError("metrics bug")

    worker = Mock(spec=Worker, run=worker_run)
    publisher = Mock(spec=MetricsPublisher, run=metrics_run, collect=AsyncMock())
    with pytest.raises(ExceptionGroup, match="TaskGroup"):
        await supervise(cast("Worker", worker), cast("MetricsPublisher", publisher))
    assert stopped.is_set()


def test_inspector_preserves_binary_fields(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "output.msgpack"
    path.write_bytes(OutcomeCodec.encode(Outcome(RawMessage("images", "1-0", {b"\xff": b"\x00"}), "skipped")))
    assert main(["inspect-output", str(path)]) == 0
    output = capsys.readouterr().out
    assert '"key_base64": "/w=="' in output
    assert '"value_base64": "AA=="' in output


def test_config_validation_does_not_connect(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("models:\n  example:\n    name: model\nrouting:\n  default_targets: [example]\n")
    assert main(["validate-config", "--config", str(path)]) == 0
