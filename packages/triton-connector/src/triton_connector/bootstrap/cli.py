"""Command-line worker startup, configuration checks and binary output inspection."""

import argparse
import asyncio
import base64
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from loguru import logger

from triton_connector.adapters.events import OutcomeCodec, unpack_value
from triton_connector.bootstrap.composition import build_extensions, run_application
from triton_connector.bootstrap.config import load_config


def _json_value(value: object) -> object:
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in cast("Mapping[object, object]", value).items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in cast("Sequence[object]", value)]
    return value


def inspect_output(payload: bytes) -> str:
    """Render the envelope with lossless base64 representations of producer fields."""
    outcome = OutcomeCodec.decode(payload)
    record = cast("dict[str, object]", unpack_value(payload))
    record["source"] = {
        "stream": outcome.source.stream,
        "entry_id": outcome.source.entry_id,
        "fields": [
            {
                "key_base64": base64.b64encode(key).decode("ascii"),
                "value_base64": base64.b64encode(value).decode("ascii"),
            }
            for key, value in outcome.source.fields.items()
        ],
    }
    return json.dumps(_json_value(record), ensure_ascii=False, indent=2)


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch commands, reporting unexpected failures at the process boundary."""
    parser = argparse.ArgumentParser(prog="triton-connector", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "validate-config"):
        subcommand = commands.add_parser(command)
        subcommand.add_argument("--config", required=True, type=Path)
    inspector = commands.add_parser("inspect-output")
    inspector.add_argument("path", help="Binary MessagePack file, or - for stdin")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect-output":
            payload = sys.stdin.buffer.read() if args.path == "-" else Path(args.path).read_bytes()
            sys.stdout.write(inspect_output(payload) + "\n")
        else:
            settings = load_config(args.config)
            if args.command == "validate-config":
                build_extensions(settings)
                sys.stdout.write("Configuration is valid.\n")
            else:
                asyncio.run(run_application(settings))
    except KeyboardInterrupt:
        return 130
    except Exception:  # noqa: BLE001 -- Final process boundary must report every failure.
        logger.exception("Command failed")
        return 1
    return 0
