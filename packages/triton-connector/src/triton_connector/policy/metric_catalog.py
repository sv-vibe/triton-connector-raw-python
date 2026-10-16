"""Effect-free built-in metric definitions consumed by emitters and documentation."""

from dataclasses import dataclass
from typing import Literal

MetricKind = Literal["counter", "gauge", "histogram"]
HISTOGRAM_SUFFIXES = ("count", "sum", "p50", "p95", "p99")


@dataclass(frozen=True, slots=True)
class MetricDefinition:
    """Describe one built-in measure or explicitly open external family."""

    key: str
    component: str
    measure: str
    kind: MetricKind
    unit: str
    description: str
    values: tuple[str, ...] = ()

    def resolve(self, value: str) -> str:
        """Resolve a dynamic family, checking finite runtime outcome/reason names."""
        if "{value}" not in self.measure:
            raise ValueError("resolve requires a metric family")
        if self.values and value not in self.values:
            raise ValueError(f"unsupported {self.key} metric value: {value}")
        return self.measure.replace("{value}", value)


DRAIN_TIMEOUTS = MetricDefinition(
    "DRAIN_TIMEOUTS", "configured component", "drain_timeouts", "counter", "count", "Shutdown drain deadlines reached."
)
STATE_BOOTSTRAP_MS = MetricDefinition(
    "STATE_BOOTSTRAP_MS",
    "configured component",
    "state_bootstrap_ms",
    "histogram",
    "ms",
    "Successful initial side-state hydration duration, including retries; recorded once at startup.",
)
RETRIES = MetricDefinition(
    "RETRIES", "configured component", "retries", "counter", "count", "Retryable operations scheduled for retry."
)
INPUT_READ_MS = MetricDefinition(
    "INPUT_READ_MS",
    "configured component",
    "input_read_ms",
    "histogram",
    "ms",
    "Each successful input read duration, including blocking wait and retries; recorded even for empty reads.",
)
STATE_CAPACITY_ERRORS = MetricDefinition(
    "STATE_CAPACITY_ERRORS",
    "configured component",
    "state_capacity_errors",
    "counter",
    "count",
    "Side-state key capacity failures.",
)
STATE_KEYS = MetricDefinition(
    "STATE_KEYS",
    "configured component",
    "state_keys",
    "gauge",
    "count",
    "Live and tombstoned side-state keys after each successful bootstrap or polled state update.",
)
RECEIVED = MetricDefinition(
    "RECEIVED",
    "configured component",
    "received",
    "counter",
    "count",
    "Messages in each intake/recovery batch, including duplicates; incremented before deduplication.",
)
DUPLICATES = MetricDefinition(
    "DUPLICATES",
    "configured component",
    "duplicates",
    "counter",
    "count",
    "One increment when an intake/recovery message is already queued or active.",
)
PENDING = MetricDefinition(
    "PENDING",
    "configured component",
    "pending",
    "gauge",
    "count",
    "Queued image references after enqueue and each dispatch pass.",
)
IN_FLIGHT = MetricDefinition(
    "IN_FLIGHT",
    "configured component",
    "in_flight",
    "gauge",
    "count",
    "Active image processing tasks on each dispatch pass.",
)
OLDEST_QUEUE_WAIT_MS = MetricDefinition(
    "OLDEST_QUEUE_WAIT_MS",
    "configured component",
    "oldest_queue_wait_ms",
    "gauge",
    "ms",
    "Oldest queued reference age on each dispatch pass; zero when empty.",
)
INPUT_FETCH_MS = MetricDefinition(
    "INPUT_FETCH_MS",
    "configured component",
    "input_fetch_ms",
    "histogram",
    "ms",
    "Successful payload fetch duration, including retries, for processing and scheduler skips.",
)
SKIPPED = MetricDefinition(
    "SKIPPED",
    "configured component",
    "skipped_{value}",
    "counter",
    "count",
    "One increment after a scheduler skip outcome commits, split by expiry/capacity reason.",
    ("expired", "capacity"),
)
IMAGE_AGE_MS = MetricDefinition(
    "IMAGE_AGE_MS",
    "configured component",
    "image_age_ms",
    "histogram",
    "ms",
    "Image age on every processing attempt; falls back to the enqueue timestamp when capture time is absent.",
)
REDIS_WAIT_MS = MetricDefinition(
    "REDIS_WAIT_MS",
    "configured component",
    "redis_wait_ms",
    "histogram",
    "ms",
    "Time since the Redis entry timestamp on every processing attempt.",
)
ROUTE_MS = MetricDefinition(
    "ROUTE_MS",
    "configured component",
    "route_ms",
    "histogram",
    "ms",
    "Successful router call duration on each processing attempt; exceptions do not record a sample.",
)
IMAGE_LOAD_MS = MetricDefinition(
    "IMAGE_LOAD_MS",
    "configured component",
    "image_load_ms",
    "histogram",
    "ms",
    "Successful image load duration, including retries, when the router selects at least one target.",
)
PROCESSING_MS = MetricDefinition(
    "PROCESSING_MS",
    "configured component",
    "processing_ms",
    "histogram",
    "ms",
    "Processing duration for each terminal outcome, including handled failures; "
    "excludes payload fetch and outcome commit.",
)
INFERENCE_MS = MetricDefinition(
    "INFERENCE_MS",
    "configured model alias",
    "inference_ms",
    "histogram",
    "ms",
    "Inference duration after acquiring a slot, including retries; recorded for successful and failed results.",
)
MODEL_RESULT = MetricDefinition(
    "MODEL_RESULT",
    "configured model alias",
    "{value}",
    "counter",
    "count",
    "One increment per finished model attempt: errors for an error result, otherwise completed.",
    ("errors", "completed"),
)
OUTCOME_WRITE_MS = MetricDefinition(
    "OUTCOME_WRITE_MS",
    "configured component",
    "outcome_write_ms",
    "histogram",
    "ms",
    "Successful atomic outcome commit/ack duration, including retries, before recording its outcome counter.",
)
OUTCOME = MetricDefinition(
    "OUTCOME",
    "configured component",
    "{value}",
    "counter",
    "count",
    "One increment after every successful image outcome commit, including no-route and scheduler skips.",
    ("completed", "partial", "error", "skipped"),
)
EVENT_LOOP_DELAY_MS = MetricDefinition(
    "EVENT_LOOP_DELAY_MS",
    "worker",
    "event_loop_delay_ms",
    "gauge",
    "ms",
    "Single event-loop yield delay during each process sampling pass.",
)
CPU_PERCENT = MetricDefinition(
    "CPU_PERCENT",
    "worker",
    "cpu_percent",
    "gauge",
    "percent",
    "Process CPU usage since the preceding call, recorded on each successful process sample.",
)
RSS_BYTES = MetricDefinition(
    "RSS_BYTES", "worker", "rss_bytes", "gauge", "bytes", "Process resident memory on each successful process sample."
)
TRITON_SERIES_DROPPED = MetricDefinition(
    "TRITON_SERIES_DROPPED",
    "metrics",
    "triton_series_dropped",
    "counter",
    "count",
    "New Triton source series rejected at the sampler bound.",
)
TRITON_STAT = MetricDefinition(
    "TRITON_STAT",
    "triton/{endpoint}/{model}/{version}",
    "{value}",
    "gauge",
    "source count or ns",
    "Open Triton statistics family: inference_count, execution_count and every inference_stats "
    "{phase}_{field}; finite nonnegative cumulative values, preserving source units (count or nanoseconds).",
)
COUNTER_RESETS = MetricDefinition(
    "COUNTER_RESETS",
    "triton/{endpoint}/{model}/{version}",
    "counter_resets",
    "counter",
    "count",
    "Observed decreases in Triton source counters.",
)
TRITON_RATE = MetricDefinition(
    "TRITON_RATE",
    "triton/{endpoint}/{model}/{version}",
    "{value}_per_second",
    "gauge",
    "source count/s or ns/s",
    "Open Triton statistics family: reset-safe delta per second for each source statistic after a previous sample; "
    "source count or nanosecond units per second.",
)
PROMETHEUS_SAMPLES_DROPPED = MetricDefinition(
    "PROMETHEUS_SAMPLES_DROPPED",
    "metrics",
    "prometheus_samples_dropped",
    "counter",
    "count",
    "Scrapes truncated at the configured sample bound.",
)
INVALID_SAMPLES = MetricDefinition(
    "INVALID_SAMPLES", "metrics", "invalid_samples", "counter", "count", "Nonfinite Prometheus sample values rejected."
)
PROMETHEUS_SAMPLE = MetricDefinition(
    "PROMETHEUS_SAMPLE",
    "prometheus/{url}/{sorted labels}",
    "{value}",
    "gauge",
    "source-defined",
    "Open Prometheus family: every finite sample name, preserving server/GPU names, labels and source units; "
    "counters and histogram buckets are sampled as current gauges.",
)
PUBLISH_FAILURES = MetricDefinition(
    "PUBLISH_FAILURES", "metrics", "publish_failures", "counter", "count", "Retryable metric sink delivery failures."
)
SAMPLE_FAILURES = MetricDefinition(
    "SAMPLE_FAILURES", "metrics", "sample_failures", "counter", "count", "Handled sampler failures, including timeouts."
)
BUFFER_DROPPED = MetricDefinition(
    "BUFFER_DROPPED",
    "metrics",
    "buffer_dropped",
    "counter",
    "count",
    "Oldest unpublished records dropped at the publisher buffer bound.",
)
DROPPED_SERIES = MetricDefinition(
    "DROPPED_SERIES",
    "metrics",
    "dropped_series",
    "gauge",
    "count",
    "Cumulative new-series recordings rejected at the shared accumulator bound; always emitted.",
)

DEFINITIONS = (
    DRAIN_TIMEOUTS,
    STATE_BOOTSTRAP_MS,
    RETRIES,
    INPUT_READ_MS,
    STATE_CAPACITY_ERRORS,
    STATE_KEYS,
    RECEIVED,
    DUPLICATES,
    PENDING,
    IN_FLIGHT,
    OLDEST_QUEUE_WAIT_MS,
    INPUT_FETCH_MS,
    SKIPPED,
    IMAGE_AGE_MS,
    REDIS_WAIT_MS,
    ROUTE_MS,
    IMAGE_LOAD_MS,
    PROCESSING_MS,
    INFERENCE_MS,
    MODEL_RESULT,
    OUTCOME_WRITE_MS,
    OUTCOME,
    EVENT_LOOP_DELAY_MS,
    CPU_PERCENT,
    RSS_BYTES,
    TRITON_SERIES_DROPPED,
    TRITON_STAT,
    COUNTER_RESETS,
    TRITON_RATE,
    PROMETHEUS_SAMPLES_DROPPED,
    INVALID_SAMPLES,
    PROMETHEUS_SAMPLE,
    PUBLISH_FAILURES,
    SAMPLE_FAILURES,
    BUFFER_DROPPED,
    DROPPED_SERIES,
)
