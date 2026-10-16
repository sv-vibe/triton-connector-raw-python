# Runtime metrics and custom routers

The worker, model results, samplers and custom routers share one bounded
[`MetricsRecorder`](../packages/triton-contracts/src/triton_contracts/ports.py).
Redis stream records preserve four fields: `component`, `measure`, `ts` (epoch
milliseconds) and `value` (a finite numeric value encoded as text). The default
stream is `metrics`; configure `metrics_stream` to change it. Model components
use configured model aliases, while application metrics use the configured
`component` (default `triton-connector`). Process metrics always use `worker`.

## Recording and publication

`increment(component, measure, value=1.0)` adds a finite nonnegative amount to a
lifetime counter. `gauge(component, measure, value)` replaces the current value.
`observe(component, measure, value)` records a distribution: published names add
`_count`, `_sum`, `_p50`, `_p95` and `_p99`. Counts and sums are cumulative;
nearest-rank percentiles use the most recent `metrics.max_samples` observations.
Snapshots do not reset values. Gauges may be negative; timestamps and image ages
follow producer clocks.

The accumulator holds at most `metrics.max_series` distinct `(component, measure)`
pairs shared by all producers. New recordings beyond that bound increase
`metrics/dropped_series`; existing series keep updating. Changing the aggregation
kind of an existing pair raises `ValueError`, as do nonfinite values and negative
counter increments. Use stable names and bounded components. Custom metrics use
an open string API and do not need built-in catalog entries. Avoid colliding with
built-in component/measure pairs or generated histogram suffixes.

Publication samples the process and Triton statistics, plus configured
`metrics.triton_metrics_urls`, every `metrics.interval_s`. Each sampler has a
timeout; handled sampling failures increment `metrics/sample_failures` and leave
other samplers running. The publication buffer holds at most `metrics.max_buffer`
records, drops its oldest record on overflow, and retains its bounded batch after
retryable delivery failures. Redis writes use pipelines of
`metrics.pipeline_size` records. Delivery counters appear in a subsequent
snapshot; collection also runs after worker shutdown. This stream is best-effort
observability: retrying a partially accepted pipeline may repeat samples.

## Router example

Save the following as `custom_router.py` in an importable module location. It
routes every image to the configured model alias `detector` and records one
counter, gauge and timing distribution. Its routing signature stays unchanged.

```python
import time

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
```

Configure the factory alongside its model alias:

```yaml
models:
  detector:
    name: served_model
    version: "1"
plugins:
  router: custom_router:create_router
```

Factories accepting the `metrics` keyword (including `**kwargs`) receive the
same recorder as the worker and publisher. Legacy zero-argument router factories
remain supported. Signature binding chooses the call before invocation; a
`TypeError` raised inside a factory propagates without a second invocation.
Configuration validation creates extensions with a standalone bounded recorder
and opens no Redis/Triton clients. Factory code should therefore avoid external
side effects during construction.

## Generated catalog

Definitions live in the effect-free
[`metric_catalog.py`](../packages/triton-connector/src/triton_connector/policy/metric_catalog.py)
and built-in emitters reference them directly. Finite families expand all allowed
values below. Open Triton/Prometheus families explicitly retain server-defined
names; `{value}` denotes an arbitrary external statistic or sample name. Their
source cardinality is bounded independently of the shared accumulator.

Check source/catalog agreement and documentation without modifying files:

```sh
uv run --no-sync python scripts/check_metrics_catalog.py
```

After intentionally changing definitions and emitters, regenerate with
`uv run --no-sync python scripts/check_metrics_catalog.py --write`. The checker
rejects uncatalogued built-in recordings, unused definitions and aggregation-kind
mismatches. Architecture tests also exercise rejected drift. Custom plugin metrics
are intentionally outside this built-in scan.

<!-- BEGIN GENERATED METRICS -->

| Component | Measure(s) | Kind | Unit | Meaning and emission condition |
| --- | --- | --- | --- | --- |
| `configured component` | `drain_timeouts` | counter | count | Shutdown drain deadlines reached. |
| `configured component` | `state_bootstrap_ms_count`, `state_bootstrap_ms_sum`, `state_bootstrap_ms_p50`, `state_bootstrap_ms_p95`, `state_bootstrap_ms_p99` | histogram | count: observations; sum/percentiles: ms | Successful initial side-state hydration duration, including retries; recorded once at startup. |
| `configured component` | `retries` | counter | count | Retryable operations scheduled for retry. |
| `configured component` | `input_read_ms_count`, `input_read_ms_sum`, `input_read_ms_p50`, `input_read_ms_p95`, `input_read_ms_p99` | histogram | count: observations; sum/percentiles: ms | Each successful input read duration, including blocking wait and retries; recorded even for empty reads. |
| `configured component` | `state_capacity_errors` | counter | count | Side-state key capacity failures. |
| `configured component` | `state_keys` | gauge | count | Live and tombstoned side-state keys after each successful bootstrap or polled state update. |
| `configured component` | `received` | counter | count | Messages in each intake/recovery batch, including duplicates; incremented before deduplication. |
| `configured component` | `duplicates` | counter | count | One increment when an intake/recovery message is already queued or active. |
| `configured component` | `pending` | gauge | count | Queued image references after enqueue and each dispatch pass. |
| `configured component` | `in_flight` | gauge | count | Active image processing tasks on each dispatch pass. |
| `configured component` | `oldest_queue_wait_ms` | gauge | ms | Oldest queued reference age on each dispatch pass; zero when empty. |
| `configured component` | `input_fetch_ms_count`, `input_fetch_ms_sum`, `input_fetch_ms_p50`, `input_fetch_ms_p95`, `input_fetch_ms_p99` | histogram | count: observations; sum/percentiles: ms | Successful payload fetch duration, including retries, for processing and scheduler skips. |
| `configured component` | `skipped_expired`, `skipped_capacity` | counter | count | One increment after a scheduler skip outcome commits, split by expiry/capacity reason. |
| `configured component` | `image_age_ms_count`, `image_age_ms_sum`, `image_age_ms_p50`, `image_age_ms_p95`, `image_age_ms_p99` | histogram | count: observations; sum/percentiles: ms | Image age on every processing attempt; falls back to the enqueue timestamp when capture time is absent. |
| `configured component` | `redis_wait_ms_count`, `redis_wait_ms_sum`, `redis_wait_ms_p50`, `redis_wait_ms_p95`, `redis_wait_ms_p99` | histogram | count: observations; sum/percentiles: ms | Time since the Redis entry timestamp on every processing attempt. |
| `configured component` | `route_ms_count`, `route_ms_sum`, `route_ms_p50`, `route_ms_p95`, `route_ms_p99` | histogram | count: observations; sum/percentiles: ms | Successful router call duration on each processing attempt; exceptions do not record a sample. |
| `configured component` | `image_load_ms_count`, `image_load_ms_sum`, `image_load_ms_p50`, `image_load_ms_p95`, `image_load_ms_p99` | histogram | count: observations; sum/percentiles: ms | Successful image load duration, including retries, when the router selects at least one target. |
| `configured component` | `processing_ms_count`, `processing_ms_sum`, `processing_ms_p50`, `processing_ms_p95`, `processing_ms_p99` | histogram | count: observations; sum/percentiles: ms | Processing duration for each terminal outcome, including handled failures; excludes payload fetch and outcome commit. |
| `configured model alias` | `inference_ms_count`, `inference_ms_sum`, `inference_ms_p50`, `inference_ms_p95`, `inference_ms_p99` | histogram | count: observations; sum/percentiles: ms | Inference duration after acquiring a slot, including retries; recorded for successful and failed results. |
| `configured model alias` | `errors`, `completed` | counter | count | One increment per finished model attempt: errors for an error result, otherwise completed. |
| `configured component` | `outcome_write_ms_count`, `outcome_write_ms_sum`, `outcome_write_ms_p50`, `outcome_write_ms_p95`, `outcome_write_ms_p99` | histogram | count: observations; sum/percentiles: ms | Successful atomic outcome commit/ack duration, including retries, before recording its outcome counter. |
| `configured component` | `completed`, `partial`, `error`, `skipped` | counter | count | One increment after every successful image outcome commit, including no-route and scheduler skips. |
| `worker` | `event_loop_delay_ms` | gauge | ms | Single event-loop yield delay during each process sampling pass. |
| `worker` | `cpu_percent` | gauge | percent | Process CPU usage since the preceding call, recorded on each successful process sample. |
| `worker` | `rss_bytes` | gauge | bytes | Process resident memory on each successful process sample. |
| `metrics` | `triton_series_dropped` | counter | count | New Triton source series rejected at the sampler bound. |
| `triton/{endpoint}/{model}/{version}` | `{value}` | gauge | source count or ns | Open Triton statistics family: inference_count, execution_count and every inference_stats {phase}_{field}; finite nonnegative cumulative values, preserving source units (count or nanoseconds). |
| `triton/{endpoint}/{model}/{version}` | `counter_resets` | counter | count | Observed decreases in Triton source counters. |
| `triton/{endpoint}/{model}/{version}` | `{value}_per_second` | gauge | source count/s or ns/s | Open Triton statistics family: reset-safe delta per second for each source statistic after a previous sample; source count or nanosecond units per second. |
| `metrics` | `prometheus_samples_dropped` | counter | count | Scrapes truncated at the configured sample bound. |
| `metrics` | `invalid_samples` | counter | count | Nonfinite Prometheus sample values rejected. |
| `prometheus/{url}/{sorted labels}` | `{value}` | gauge | source-defined | Open Prometheus family: every finite sample name, preserving server/GPU names, labels and source units; counters and histogram buckets are sampled as current gauges. |
| `metrics` | `publish_failures` | counter | count | Retryable metric sink delivery failures. |
| `metrics` | `sample_failures` | counter | count | Handled sampler failures, including timeouts. |
| `metrics` | `buffer_dropped` | counter | count | Oldest unpublished records dropped at the publisher buffer bound. |
| `metrics` | `dropped_series` | gauge | count | Cumulative new-series recordings rejected at the shared accumulator bound; always emitted. |

<!-- END GENERATED METRICS -->
