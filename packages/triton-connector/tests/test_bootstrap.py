"""Composition, plugin dispatch and CLI contract checks."""

import asyncio
import sys
from pathlib import Path
from types import ModuleType
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from triton_connector.adapters.events import OutcomeCodec
from triton_connector.adapters.metrics import MetricsPublisher
from triton_connector.application.worker import Worker
from triton_connector.bootstrap.cli import main
from triton_connector.bootstrap.composition import build_extensions, supervise
from triton_connector.bootstrap.config import AppSettings
from triton_connector.policy.metrics import MetricsAccumulator
from triton_contracts.events import ModelTarget, Outcome, RawMessage, RoutingSnapshot
from triton_contracts.ports import MetricsRecorder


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


@pytest.mark.parametrize("standalone", [False, True])
def test_router_factory_receives_metrics(monkeypatch: pytest.MonkeyPatch, *, standalone: bool) -> None:
    module = ModuleType("test_metrics_router")
    captured: list[MetricsRecorder] = []

    def create_router(*, metrics: MetricsRecorder) -> object:
        captured.append(metrics)
        metrics.increment("custom-router", "constructed")
        return Mock(route=lambda *_args: ())

    monkeypatch.setattr(module, "create_router", create_router, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    settings = AppSettings.model_validate(
        {"models": {"m": {"name": "m"}}, "plugins": {"router": "test_metrics_router:create_router"}}
    )
    recorder = MetricsAccumulator()
    if standalone:
        build_extensions(settings)
    else:
        build_extensions(settings, metrics=recorder)
        assert captured == [recorder]
    assert cast("MetricsAccumulator", captured[0]).snapshot(0)[0].measure == "constructed"


def test_router_factory_zero_arguments_remains_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("test_legacy_router")
    router = Mock(route=lambda *_args: ())
    monkeypatch.setattr(module, "create_router", lambda: router, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    settings = AppSettings.model_validate(
        {"models": {"m": {"name": "m"}}, "plugins": {"router": "test_legacy_router:create_router"}}
    )
    assert build_extensions(settings).router is router


def test_router_factory_body_type_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("test_failing_router")
    calls = 0

    def create_router(*, metrics: MetricsRecorder) -> object:
        nonlocal calls
        del metrics
        calls += 1
        raise TypeError("factory body failure")

    monkeypatch.setattr(module, "create_router", create_router, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    settings = AppSettings.model_validate(
        {"models": {"m": {"name": "m"}}, "plugins": {"router": "test_failing_router:create_router"}}
    )
    with pytest.raises(TypeError, match="factory body failure"):
        build_extensions(settings)
    assert calls == 1


_CUSTOM_ROUTER_EXAMPLE = """import time

from triton_contracts.events import ImageEvent, ModelTarget, RoutingSnapshot
from triton_contracts.ports import MetricsRecorder


class CustomRouter:
    def __init__(self, metrics: MetricsRecorder) -> None:
        self.metrics = metrics

    def route(self, event: ImageEvent, snapshot: RoutingSnapshot) -> tuple[ModelTarget, ...]:
        started = time.perf_counter()
        self.metrics.increment("custom-router", "decisions")
        self.metrics.gauge("custom-router", "state_streams", float(len(snapshot.versions)))
        targets = (ModelTarget("detector", "1"),)
        self.metrics.observe("custom-router", "decision_ms", (time.perf_counter() - started) * 1000)
        return targets


def create_router(*, metrics: MetricsRecorder) -> CustomRouter:
    return CustomRouter(metrics)
"""


def test_documented_router_records_all_kinds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "custom_router.py").write_text(_CUSTOM_ROUTER_EXAMPLE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "custom_router", raising=False)
    settings = AppSettings.model_validate(
        {"models": {"detector": {"name": "m"}}, "plugins": {"router": "custom_router:create_router"}}
    )
    recorder = MetricsAccumulator()
    extensions = build_extensions(settings, metrics=recorder)
    event = extensions.event_adapter.decode(RawMessage("images", "1-0", {b"image_bytes": b"jpeg"}))
    assert extensions.router.route(event, RoutingSnapshot({}, {})) == (ModelTarget("detector", "1"),)
    values = {metric.measure: metric.value for metric in recorder.snapshot(123)}
    assert values["decisions"] == 1
    assert values["state_streams"] == 0
    assert values["decision_ms_count"] == 1
    assert values["decision_ms_sum"] >= 0
