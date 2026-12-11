"""E2E test harness: push images to Redis, wait for connector to process, collect results."""

import json
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import redis

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator
from redis.exceptions import RedisError
from tqdm import tqdm
from triton_contracts.events import Outcome, Value

from triton_deploy_tools._optional import redis_connection
from triton_deploy_tools.inference.detection_io import collect_image_paths
from triton_deploy_tools.models.constants import MILLISECONDS_PER_SECOND
from triton_deploy_tools.models.detection import (
    Detection,
    FolderInferenceResult,
    ImageDetectionResult,
)
from triton_deploy_tools.models.metrics import TimeMetric
from triton_deploy_tools.testing.stream_populator import ImageStreamEntry
from triton_deploy_tools.testing.stream_writer import populate_stream

POLL_INTERVAL_S = 0.5


class E2ETestConfig(BaseModel):
    """Configuration for the E2E test harness."""

    model_config = ConfigDict(frozen=True)

    redis_url: str = "redis://redis:6379"
    input_stream: str = "camera_images"
    output_stream: str = "detection_results"
    model_name: str = "yolo11s"
    consumer_group: str = "e2e-test"
    target_size: int | tuple[int, int] = Field(default=640)
    end2end: bool = False
    timeout_s: float = Field(default=30.0, gt=0.0)

    @field_validator("target_size")
    @classmethod
    def _validate_target_size(cls, v: int | tuple[int, int]) -> int | tuple[int, int]:
        dims = (v, v) if isinstance(v, int) else v
        for dim in dims:
            if dim <= 0:
                msg = f"Image dimension {dim} must be positive"
                raise ValueError(msg)
        return v


def output_tail(client: "redis.Redis", stream: str) -> bytes:
    """Capture a concrete ID before submission, including when the output stream does not exist."""
    rows: Any = client.xrevrange(stream, count=1)
    if len(rows) == 0:
        return b"0-0"
    entry_id = rows[0][0]
    if not isinstance(entry_id, bytes):
        raise TypeError("Binary Redis stream IDs must be bytes")
    return entry_id


def deserialize_detections(raw_detections: str | list[dict[str, object]]) -> list[Detection]:
    """Read historical JSON detection lists for result-file interoperability."""
    if isinstance(raw_detections, str):
        parsed: list[dict[str, object]] = json.loads(raw_detections)
    else:
        parsed = raw_detections
    return [Detection.model_validate(d) for d in parsed]


def _decode_result(fields: dict[bytes, bytes]) -> Outcome:
    from triton_connector.api import decode_outcome  # noqa: PLC0415 - optional pipeline-testing API.

    payload = fields.get(b"data")
    if payload is None:
        raise ValueError("Worker result has no MessagePack data field")
    return decode_outcome(payload)


def _worker_detection(prediction: Mapping[str, Value]) -> Detection:
    coords = prediction.get("xyxy")
    if coords is None:
        return Detection.model_validate(prediction)
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:  # noqa: PLR2004 - four box coordinates.
        raise ValueError("Worker detection xyxy must contain four coordinates")
    return Detection.model_validate(
        {
            **prediction,
            **dict(zip(("x1", "y1", "x2", "y2"), coords, strict=True)),
            "class_name": prediction.get("label", ""),
        }
    )


class ConnectorE2ETestHarness:
    """Drives E2E tests: push images -> Redis -> connector -> Triton -> Redis -> collect results."""

    def __init__(self, config: E2ETestConfig) -> None:
        """Connect to Redis and establish the initial private output cursor."""
        self._config = config
        self._redis: redis.Redis = redis_connection(config.redis_url)
        try:
            self._cursor = output_tail(self._redis, config.output_stream)
        except (RedisError, TypeError):
            self._redis.close()
            raise

    def close(self) -> None:
        """Close this harness's binary Redis connection."""
        self._redis.close()

    @property
    def config(self) -> E2ETestConfig:
        """Return the harness configuration."""
        return self._config

    def push_test_images(self, image_paths: list[Path]) -> list[str]:
        """Push images to Redis input stream via XADD. Returns list of message IDs."""
        entries = (
            ImageStreamEntry(
                data=path.read_bytes(),
                request_id=uuid.uuid4().hex,
                model_name=self._config.model_name,
                image_name=path.name,
            )
            for path in image_paths
        )
        result = populate_stream(
            self._redis,
            self._config.input_stream,
            tqdm(entries, total=len(image_paths), desc="Pushing images", unit="img"),
        )
        return result.message_ids

    def collect_results(
        self,
        expected_count: int,
        timeout_s: float | None = None,
        *,
        expected_ids: set[str] | None = None,
    ) -> list[ImageDetectionResult]:
        """Collect unique matching-stream/model results, returning partial results on timeout.

        Supplying expected_ids restricts collection to that newly submitted set.
        The full runner always supplies it and requires complete collection.
        """
        effective_timeout = timeout_s if timeout_s is not None else self._config.timeout_s
        results: list[ImageDetectionResult] = []
        seen: set[tuple[str, str]] = set()
        deadline = time.monotonic() + effective_timeout
        block_ms = int(POLL_INTERVAL_S * MILLISECONDS_PER_SECOND)

        while len(results) < expected_count and time.monotonic() < deadline:
            raw_messages: Any = self._redis.xread(
                streams={self._config.output_stream: self._cursor},
                count=expected_count - len(results),
                block=block_ms,
            )

            if not raw_messages:
                continue

            for _stream_name, entries in raw_messages:
                for msg_id, fields in entries:
                    self._cursor = msg_id
                    outcome = _decode_result(fields)
                    identity = (outcome.source.stream, outcome.source.entry_id)
                    if outcome.source.stream != self._config.input_stream or identity in seen:
                        continue
                    if expected_ids is not None and outcome.source.entry_id not in expected_ids:
                        continue
                    if not any(result.model == self._config.model_name for result in outcome.results):
                        continue
                    result = self._parse_outcome(outcome)
                    seen.add(identity)
                    results.append(result)

        if len(results) < expected_count:
            logger.warning(
                "Timeout: collected {}/{} results in {:.1f}s",
                len(results),
                expected_count,
                effective_timeout,
            )
        else:
            logger.info("Collected all {} results", len(results))

        return results

    def _parse_result_message(
        self,
        fields: dict[bytes, bytes],
        msg_id: bytes,
    ) -> ImageDetectionResult:
        logger.debug("Parsing worker result {}", msg_id)
        return self._parse_outcome(_decode_result(fields))

    def _parse_outcome(self, outcome: Outcome) -> ImageDetectionResult:
        selected = next((result for result in outcome.results if result.model == self._config.model_name), None)
        if selected is None or selected.error or outcome.status in {"error", "skipped"}:
            raise ValueError(f"Worker did not produce successful detections: {outcome.reason or selected}")
        if selected.kind != "detection":
            raise ValueError(f"Expected detection output, got {selected.kind}")
        original = outcome.source.fields
        image_name = original.get(b"image_name", original.get(b"image_path", outcome.source.entry_id.encode()))
        return ImageDetectionResult(
            image_path=image_name.decode("utf-8", errors="replace"),
            model_name=selected.model,
            detections=[_worker_detection(prediction) for prediction in selected.predictions],
            inference_time_ms=TimeMetric(selected.elapsed_ms),
        )

    def run_through_connector(self, image_dir: Path) -> FolderInferenceResult:
        """Full E2E: push images -> wait for connector to process -> collect results."""
        image_paths = collect_image_paths(image_dir)

        total_start = time.perf_counter()
        self._cursor = output_tail(self._redis, self._config.output_stream)
        message_ids = self.push_test_images(image_paths)
        expected_ids = set(message_ids)
        results = self.collect_results(expected_count=len(expected_ids), expected_ids=expected_ids)
        if len(results) != len(expected_ids):
            raise TimeoutError(f"Incomplete E2E run: collected {len(results)}/{len(expected_ids)} submitted inputs")
        total_time_s = time.perf_counter() - total_start

        avg_time_ms = (total_time_s * MILLISECONDS_PER_SECOND / len(results)) if results else 0.0

        logger.info(
            "E2E test complete: {} images, {:.2f}s total, {:.1f}ms avg",
            len(results),
            total_time_s,
            avg_time_ms,
        )

        return FolderInferenceResult(
            model_name=self._config.model_name,
            results=results,
            total_time_s=total_time_s,
            avg_time_ms=avg_time_ms,
        )
