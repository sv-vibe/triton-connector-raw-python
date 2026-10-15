"""Reference runner uses deployment effects and only the public worker entrypoint."""

from pathlib import Path

import pytest

from scripts.check_architecture import check_sources


def test_reference_runner_uses_only_public_runtime_api() -> None:
    root = Path(__file__).resolve().parents[2]
    sources = {"triton_deploy_tools.reference_runner": (root / "scripts/benchmark_reference.py").read_text()}
    assert not check_sources(sources)


@pytest.mark.parametrize(
    "source",
    [
        "from triton_connector.bootstrap.composition import run_application\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from triton_connector.adapters import redis\n",
        "from importlib import import_module\nimport_module('triton_connector.adapters.triton')\n",
    ],
)
def test_reference_runner_internal_runtime_import_is_rejected(source: str) -> None:
    assert check_sources({"triton_deploy_tools.reference_runner": source})
