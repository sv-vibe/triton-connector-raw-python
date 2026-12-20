# Redis → Triton

**English** · [Русский](./README.ru.md) · [Latviešu](./README.lv.md)

Read images from Redis Streams, run the models selected by the router and publish one result per image. Triton uses DALI to decode and preprocess JPEGs on the server.

## Start the worker

Install Python 3.12+, uv, Redis 6.2+ and Triton with a model repository. Edit the endpoints and model names in [worker.yaml](examples/worker.yaml). Give each worker a unique `consumer`. Workers with the same `group` share the load. Choose one client profile.

```bash
uv sync --dev --extra triton-26-09
# Альтернативный профиль: uv sync --dev --extra triton-25-03
uv run triton-connector validate-config --config examples/worker.yaml
uv run triton-connector run --config examples/worker.yaml
```

Provide JPEG bytes in `image_bytes` or a readable UTF-8 path in `image_path`. Optional fields are a MessagePack map in `metadata` and Unix time in milliseconds in `timestamp_ms`. Save the output entry’s `data` field to inspect the original fields, status, predictions and per-model errors.

```bash
uv run triton-connector inspect-output output.msgpack
```

## Recovery

The default queue holds 100,000 references for up to 30 minutes from insertion. Expired and evicted jobs return `skipped`. Publication and XACK are atomic. After a crash, inference may run again once the lease expires. Keep pending entries in the input stream until acknowledged. Use SIGINT or SIGTERM to stop reading and finish active work within the shutdown timeout.

[Metrics (EN)](DOCS.md#metrics)

## Tests

```bash
uv run python scripts/check_quality.py
uv run pytest tests/integration/test_adapters_redis.py -m integration
```
