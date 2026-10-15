"""Configuration boundaries and CLI configuration loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from triton_connector.bootstrap.config import AppSettings, load_config


def test_configuration_keeps_agreed_queue_defaults() -> None:
    config = AppSettings(models={"objects": {"name": "objects"}})
    assert config.worker.recent_window_ms == 30_000
    assert config.worker.max_wait_ms == 1_800_000
    assert config.worker.max_pending == 100_000


def test_configuration_rejects_stream_cycles() -> None:
    with pytest.raises(ValidationError, match="distinct"):
        AppSettings(input_stream="images", output_stream="images", models={"objects": {"name": "objects"}})


def test_configuration_rejects_unknown_default_model() -> None:
    with pytest.raises(ValidationError, match="Unknown model"):
        AppSettings(models={"objects": {"name": "objects"}}, routing={"default_targets": ["missing"]})


def test_yaml_load_and_environment_redis_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("models:\n  objects:\n    name: objects\n", encoding="utf-8")
    monkeypatch.setenv("TRITON_CONNECTOR_REDIS_URL", "redis://example.test:6380/2")
    config = load_config(path)
    assert config.redis_url.get_secret_value() == "redis://example.test:6380/2"


def test_configuration_requires_models() -> None:
    with pytest.raises(ValidationError):
        AppSettings(models={})
