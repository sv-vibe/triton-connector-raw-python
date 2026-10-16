# Protocols and extensions

## Input and output

Redis clients must use binary responses. `RawMessage.fields` is a mapping of bytes to bytes. The default `EventAdapter` reads these fields:

| Field | Encoding | Meaning |
| --- | --- | --- |
| `image_bytes` | JPEG bytes | Encoded image; mutually exclusive with a nonempty image path |
| `image_path` | UTF-8 | JPEG file path on the worker's filesystem |
| `metadata` | MessagePack map with string keys | Optional arbitrary nested metadata |
| `timestamp_ms` | ASCII integer | Optional image capture time, Unix milliseconds; falls back to Redis entry time |

All other input fields are allowed and preserved, including non-UTF-8 keys and values. Field names are configurable. There is no required Pydantic input-event base class: custom adapters return any object implementing the readonly `ImageEvent` properties `image_source`, `metadata`, and `timestamp_ms`. Files are read asynchronously via a thread; the worker forwards encoded bytes to server-side DALI.

The output Redis entry contains `data`, encoded as MessagePack with binary types:

```text
schema_version: 1
source: {stream, entry_id, fields: {original bytes key: original bytes value}}
status: completed | partial | error | skipped
results: [{model, version, kind, predictions, error, elapsed_ms}, ...]
reason: string | null
routing_versions: {side stream: last applied entry ID}
completed_at_ms: Unix milliseconds
```

Detection predictions contain `xyxy` in original image pixels, `confidence`, `class_id`, and `label`. Classification includes every class with `class_id`, `label`, and `confidence`; logits are normalized with numerically stable softmax when configured. No worker confidence threshold removes predictions. Server NMS/export settings determine which detections reach the worker. Successful results report the actual served model name and version; failures retain the requested alias/version when no server response exists. Model failures remain in the combined event; successful sibling results are retained. `inspect-output` renders structured JSON and lossless base64 key/value pairs for the original fields.

## Routing and side streams

Configured model keys are aliases; each `ModelSpec.name` is the served Triton model. Built-in routing uses `metadata_routes`, then `default_targets`. A configured `state_stream` overrides this route when it contains the image's `state_key_field`. The default side-stream wire format is:

```python
{b"key": b"entrance", b"value": msgpack.packb({"models": ["detector", "classifier"]}, use_bin_type=True)}
```

A MessagePack nil value is a tombstone. Each worker independently replays retained entries to captured high-water marks, retaining the latest value per `(stream, key)`, then follows updates with XREAD. State is broadcast, not divided by the input consumer group. Snapshots are recursively immutable and fixed for each image's routing and retries. Explicit empty target lists mean no route, producing a skipped outcome. Missing state falls back unless `require_state` is true. Invalid aliases/state cause an explicit error.

Retain a complete current state history or republish a snapshot before starting workers. Trimming the only update for a key loses that key on restart. Replay checks detect an unreachable captured high-water mark, but cannot infer arbitrary missing history. `max_state_keys` bounds live keys and tombstones together; exceeding it stops the worker with a visible error rather than silently evicting routing state.

## Custom Python implementations

Factories are trusted application configuration in `module:factory` form. Install their module in the worker environment. They must return objects implementing the stated methods; inheritance is optional. Existing factories are called with no arguments. Router factories may additionally accept a keyword-only `metrics: MetricsRecorder` argument; bootstrap injects the same bounded recorder used by the worker and publisher. Factory signatures are checked before invocation, and exceptions raised inside a factory propagate without retrying construction.

| Configuration | Required methods | Contract |
| --- | --- | --- |
| `plugins.event_adapter` | `decode(RawMessage)` | Returns an `ImageEvent` |
| `plugins.router` | `route(ImageEvent, RoutingSnapshot)` | Returns tuple of `ModelTarget(alias, version)` |
| `plugins.state_decoder` | `decode(RawMessage)` | Returns `StateUpdate` |
| `plugins.prediction_decoders.<kind>` | `validate_metadata(spec, metadata)`, `decode(spec, target, output)` | Validates declared tensors; returns `ModelResult` |

Factories are never selected from incoming Redis content. A custom `kind` requires a matching prediction decoder. Custom input events may add any attributes; retain raw producer fields in `RawMessage`, not by reconstructing them from your event object. Raise `PermanentError` for terminal input/contract failures and `RetryableError` for recoverable effects. Unexpected exceptions are reported and are not silently retried.

The public `triton_connector.api` exposes `encode_outcome`, `decode_outcome`, and `async run(config_path, stop=asyncio.Event())`. Setting the supplied event requests graceful shutdown without installing signal handlers. For direct dependency injection, compose `Worker` with the ports in `triton_contracts.ports`.

## Delivery and scheduling

The input consumer group begins at `0-0`. Each consumer owns a renewable lease identified by a random session. Recovery claims pending work only after its owner's lease is absent; idle time alone never authorizes stealing. Atomic Lua publication verifies the session and pending owner, writes the result, then acknowledges input. Publication retries reuse the completed outcome. Redis publication is idempotent for the pending record; model inference can repeat after a crash before publication. Never delete or trim pending source payloads.

A process queues references only. Recent images (default 30 seconds) form a FIFO bucket; older images dispatch newest first. Queue expiration uses Redis enqueue time (default 30 minutes), independent of image capture time. Capacity (default 100,000 waiting references) evicts the oldest image after expired references. Each evicted/expired image gets one skipped outcome preserving its original fields. Priority is local to each process. Bounded read batches and in-flight images still temporarily hold payloads; this is not a total byte-memory limit. Oversized inputs require producer-side limits appropriate to the deployment.

On graceful shutdown, intake stops and queued/in-flight work drains for `drain_timeout_s`; unfinished work remains pending for recovery. Lost ownership aborts publication. Input, output and lease keys used by Lua must share a Redis Cluster hash slot if using Cluster; the supplied configuration targets standalone Redis. State and metric retention are operational choices; the worker does not trim streams.

## Metrics

The [runtime metric catalog](metrics.md) lists emitted names, component patterns, aggregation kinds, units and emission conditions, including dynamic Triton/Prometheus families. It also contains a custom-router example. The generated inventory and source-emission coverage are checked by the normal quality gate; use `uv run --no-sync python scripts/check_metrics_catalog.py --write` after intentionally updating definitions.

Every metric is a Redis entry with exactly `component`, `measure`, `ts`, `value`. `ts` is UTC epoch milliseconds; `value` is a finite numeric string. Stage durations use milliseconds; RSS uses bytes. Triton counter rates retain the source unit per second, so duration-counter rates use nanoseconds/second. The recorder emits counters, gauges and bounded-sample summaries; buffers and series cardinality are bounded, with overflow/failure counters. Custom routers record synchronously through `MetricsRecorder` without network calls; publication remains asynchronous and best effort.

Worker metrics cover intake, recovery, pending/active work, queue waiting/age, eviction/expiry, state bootstrap/size, load/route/inference/publication durations, retries, per-model failures, terminal statuses and shutdown. Process sampling covers RSS, CPU and loop delay. Triton statistics include endpoint/model/version counters, timing phases and reset-safe rates. Configuring `metrics.triton_metrics_urls` adds GPU/server Prometheus series (labels included in component). Missing server permissions/endpoints produce visible sampling failures while inference continues. Metrics delivery is best effort with a bounded buffer, not an audit log; a crash or overflow may lose measurements.
