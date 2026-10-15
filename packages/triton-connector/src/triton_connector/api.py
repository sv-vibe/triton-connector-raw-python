"""Stable public entry points for binary outcomes and embedded workers."""

from typing import TYPE_CHECKING

from triton_connector.adapters.events import OutcomeCodec

if TYPE_CHECKING:
    import asyncio
    from pathlib import Path

    from triton_contracts.events import Outcome


def encode_outcome(outcome: "Outcome") -> bytes:
    """Encode the versioned MessagePack result contract for producers and tests."""
    return OutcomeCodec.encode(outcome)


def decode_outcome(payload: bytes) -> "Outcome":
    """Decode and validate results without importing runtime implementation details."""
    return OutcomeCodec.decode(payload)


async def run(config_path: "Path", *, stop: "asyncio.Event") -> None:
    """Embed the configured worker; setting stop drains work without signal changes."""
    # Keep outcome-only consumers independent of startup and SDK composition imports.
    from triton_connector.bootstrap.composition import run_application  # noqa: PLC0415
    from triton_connector.bootstrap.config import load_config  # noqa: PLC0415

    await run_application(load_config(config_path), install_signal_handlers=False, stop=stop)
