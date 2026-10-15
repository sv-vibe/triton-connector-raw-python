"""Lazy optional SDK loading; dynamic access is confined to opaque vendor APIs."""

from importlib import import_module
from typing import Any


def sdk(name: str, extra: str) -> Any:  # noqa: ANN401 - opaque optional vendor SDK boundary
    """Import an optional SDK only when an operation needs it."""
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        raise ImportError(f"Install triton-deploy-tools[{extra}] to use {name}") from exc


def redis_connection(url: str) -> Any:  # noqa: ANN401 - redis-py constructor typing is opaque.
    """Create a synchronous binary Redis connection at the vendor boundary."""
    return sdk("redis", "inference").Redis.from_url(url, decode_responses=False)
