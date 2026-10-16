"""Compose owned external resources and supervise the worker with observability."""

import asyncio
import signal
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from redis.asyncio import Redis
from triton_contracts.events import ModelResult, ModelTarget
from triton_contracts.models import ModelSpec
from triton_contracts.ports import EventAdapter, MetricsRecorder, Router

from triton_connector.adapters.events import DefaultEventAdapter, FileImageLoader
from triton_connector.adapters.metrics import (
    MetricsPublisher,
    MetricsSampler,
    ProcessMetricsSampler,
    PrometheusMetricsSampler,
    TritonMetricsSampler,
)
from triton_connector.adapters.redis import (
    DefaultStateDecoder,
    RedisMetricSink,
    RedisStateSource,
    RedisStreamTransport,
    StateDecoder,
    binary_client,
)
from triton_connector.adapters.triton import DefaultPredictionDecoder, PredictionDecoder, TritonInferenceClient
from triton_connector.application.worker import Worker
from triton_connector.bootstrap.config import AppSettings
from triton_connector.bootstrap.plugins import load_factory
from triton_connector.policy.metrics import MetricsAccumulator
from triton_connector.policy.routing import MetadataStateRouter, RouteRule

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class KindDecoder:
    """Dispatch declared model kinds to validated decoder extensions."""

    def __init__(self, custom: Mapping[str, PredictionDecoder]) -> None:
        """Keep custom decoders separate from built-in detection/classification."""
        self.custom = dict(custom)
        self.default = DefaultPredictionDecoder()

    def validate_metadata(self, spec: ModelSpec, metadata: Mapping[str, object]) -> None:
        """Validate against the selected kind's explicit tensor protocol."""
        self.custom.get(spec.kind, self.default).validate_metadata(spec, metadata)

    def decode(self, spec: ModelSpec, target: ModelTarget, output: "NDArray[np.generic]") -> ModelResult:
        """Return every prediction supplied by the selected decoder."""
        return self.custom.get(spec.kind, self.default).decode(spec, target, output)


@dataclass(frozen=True)
class Extensions:
    """Validated plugin instances created before opening network resources."""

    event_adapter: EventAdapter
    router: Router
    state_decoder: StateDecoder
    prediction_decoder: PredictionDecoder


def build_extensions(settings: AppSettings, *, metrics: MetricsRecorder | None = None) -> Extensions:
    """Build structural extensions from trusted configuration factories."""
    if metrics is None:
        metrics = MetricsAccumulator(max_samples=settings.metrics.max_samples, max_series=settings.metrics.max_series)
    plugins = settings.plugins
    custom = {
        kind: cast("PredictionDecoder", load_factory(factory, ("validate_metadata", "decode")))
        for kind, factory in plugins.prediction_decoders.items()
    }
    missing = {spec.kind for spec in settings.models.values()} - {"detection", "classification"} - custom.keys()
    if missing:
        raise ValueError(f"Custom model kinds require a prediction decoder: {sorted(missing)}")
    # Targets carry configured aliases; the adapter resolves aliases to served names.
    targets = {alias: ModelTarget(alias, spec.version) for alias, spec in settings.models.items()}
    routing = settings.routing
    rule = RouteRule(
        metadata_key=routing.metadata_key,
        metadata_routes={
            key: tuple(targets[alias] for alias in aliases) for key, aliases in routing.metadata_routes.items()
        },
        default_targets=tuple(targets[alias] for alias in routing.default_targets),
        state_stream=routing.state_stream,
        state_key_field=routing.state_key_field,
        state_targets_field=routing.state_targets_field,
        require_state=routing.require_state,
    )
    return Extensions(
        cast("EventAdapter", load_factory(plugins.event_adapter, ("decode",)))
        if plugins.event_adapter
        else DefaultEventAdapter(**settings.event.model_dump()),
        cast("Router", load_factory(plugins.router, ("route",), metrics=metrics))
        if plugins.router
        else MetadataStateRouter(rule, targets),
        cast("StateDecoder", load_factory(plugins.state_decoder, ("decode",)))
        if plugins.state_decoder
        else DefaultStateDecoder(),
        KindDecoder(custom),
    )


async def supervise(worker: Worker, publisher: MetricsPublisher) -> None:
    """Join every task and propagate failures from either long-running service."""
    stop_metrics = asyncio.Event()

    async def run_worker() -> None:
        try:
            await worker.run()
        finally:
            stop_metrics.set()

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(run_worker(), name="inference-worker")
        tasks.create_task(publisher.run(stop_metrics), name="metrics-publisher")
    # Capture final drain/closure measurements before the shared Redis pool closes.
    await publisher.collect()


async def run_application(
    settings: AppSettings,
    *,
    install_signal_handlers: bool = True,
    stop: asyncio.Event | None = None,
) -> None:
    """Run until requested shutdown; own only clients and handlers created here."""
    metrics = MetricsAccumulator(max_samples=settings.metrics.max_samples, max_series=settings.metrics.max_series)
    extensions = build_extensions(settings, metrics=metrics)
    async with AsyncExitStack() as resources:
        # Redis's generic overloaded constructor is isolated at this SDK boundary.
        factory = cast("Callable[..., object]", getattr(Redis, "from_url"))  # noqa: B009 -- Opaque SDK overload.
        client = binary_client(factory(settings.redis_url.get_secret_value(), decode_responses=False))
        resources.push_async_callback(client.aclose)
        inference = TritonInferenceClient(settings.models, decoder=extensions.prediction_decoder)
        resources.push_async_callback(inference.close)
        transport = RedisStreamTransport(
            client,
            settings.input_stream,
            settings.output_stream,
            settings.group,
            settings.consumer,
            lease_ttl_ms=settings.lease_ttl_ms,
        )
        state_source = RedisStateSource(
            client,
            settings.side_streams,
            decoder=extensions.state_decoder,
            max_keys=settings.max_state_keys,
        )
        worker = Worker(
            transport=transport,
            state_source=state_source,
            event_adapter=extensions.event_adapter,
            image_loader=FileImageLoader(),
            inference=inference,
            router=extensions.router,
            metrics=metrics,
            settings=settings.worker,
            component=settings.component,
            max_state_keys=settings.max_state_keys,
        )
        samplers: list[MetricsSampler] = [
            ProcessMetricsSampler(metrics),
            TritonMetricsSampler(inference.clients, metrics),
        ]
        for url in settings.metrics.triton_metrics_urls.values():
            sampler = PrometheusMetricsSampler(url, metrics)
            resources.push_async_callback(sampler.close)
            samplers.append(sampler)
        publisher = MetricsPublisher(
            metrics,
            RedisMetricSink(client, settings.metrics_stream, pipeline_size=settings.metrics.pipeline_size),
            interval_s=settings.metrics.interval_s,
            max_buffer=settings.metrics.max_buffer,
            samplers=samplers,
        )
        loop = asyncio.get_running_loop()
        handlers: list[signal.Signals] = []

        async def external_stop() -> None:
            if stop is not None:
                await stop.wait()
                worker.request_stop()

        watcher = asyncio.create_task(external_stop(), name="external-shutdown")
        try:
            if install_signal_handlers:
                for signum in (signal.SIGINT, signal.SIGTERM):
                    loop.add_signal_handler(signum, worker.request_stop)
                    handlers.append(signum)
            await supervise(worker, publisher)
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            for signum in handlers:
                loop.remove_signal_handler(signum)
