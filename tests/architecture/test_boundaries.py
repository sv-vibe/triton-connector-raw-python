"""Executable negative cases for architecture enforcement."""

from pathlib import Path

import pytest

from scripts.check_architecture import check_sources


@pytest.mark.parametrize(
    "source",
    [
        "import redis\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import redis\n",
        "import importlib\nimportlib.import_module('redis')\n",
        "from importlib import import_module\nimport_module('redis')\n",
        "from __future__ import annotations\n",
    ],
)
def test_forbidden_direct_type_only_and_dynamic_edges(source: str) -> None:
    violations = check_sources({"triton_connector.policy.scheduler": source})
    assert violations


def test_transitive_dependency_is_rejected() -> None:
    sources = {
        "triton_connector.policy.scheduler": "import triton_connector.helpers\n",
        "triton_connector.helpers": "import redis\n",
    }
    assert check_sources(sources)


def test_tools_may_use_public_api_but_not_internal_runtime() -> None:
    assert not check_sources(
        {"triton_deploy_tools.testing.client": "from triton_connector.api import decode_outcome\n"}
    )
    assert check_sources(
        {"triton_deploy_tools.testing.client": "from triton_connector.adapters.events import OutcomeCodec\n"}
    )


def test_current_package_sources_obey_contracts() -> None:
    root = Path(__file__).resolve().parents[2]
    sources = {
        ".".join(path.relative_to(src).with_suffix("").parts): path.read_text(encoding="utf-8")
        for src in root.glob("packages/*/src")
        for path in src.rglob("*.py")
    }
    assert not check_sources(sources)


@pytest.mark.parametrize(
    "source",
    [
        "import importlib as loader\nloader.import_module('redis')\n",
        "from importlib import import_module as load\nload('redis')\n",
        "import builtins as built\nbuilt.__import__('redis')\n",
        "from builtins import __import__ as load\nload('redis')\n",
        "import importlib\nload = importlib.import_module\nload('redis')\n",
        "load = __import__\nload('redis')\n",
        "from importlib import import_module as load\nload(name='redis')\n",
        "from importlib import import_module as load\nload(variable_module)\n",
    ],
)
def test_aliased_dynamic_imports_are_rejected(source: str) -> None:
    assert check_sources({"triton_connector.policy.scheduler": source})


def test_arbitrary_method_named_import_module_is_not_a_dynamic_import() -> None:
    assert not check_sources({"triton_connector.policy.scheduler": "loader.import_module(variable)\n"})


@pytest.mark.parametrize(
    "sources",
    [
        {"triton_connector.policy.scheduler": "from ..adapters import redis_transport\n"},
        {"triton_connector.policy.__init__": "from ..adapters import redis_transport\n"},
        {
            "triton_connector.policy.scheduler": "from .. import helpers\n",
            "triton_connector.helpers": "import redis\n",
        },
        {
            "triton_connector.policy.scheduler": "import importlib as i\ni.import_module('..adapters', __package__)\n",
        },
    ],
)
def test_relative_imports_preserve_package_boundaries(sources: dict[str, str]) -> None:
    assert check_sources(sources)


def test_allowed_relative_initializer_import_is_resolved_inside_package() -> None:
    assert not check_sources(
        {
            "triton_connector.policy.__init__": "from .scheduler import PriorityScheduler\n",
            "triton_connector.policy.scheduler": "from triton_contracts.events import MessageRef\n",
        },
    )


@pytest.mark.parametrize(
    "module", ["triton_connector.adapters.inference", "triton_connector.bootstrap.plugins", "triton_contracts.events"]
)
@pytest.mark.parametrize(
    "dependency",
    [
        "torch",
        "torchvision",
        "onnx",
        "onnxruntime",
        "ultralytics",
        "fiftyone",
        "nvidia.dali",
        "tensorrt",
        "tensorflow",
        "keras",
        "jax",
        "pycocotools",
        "modelopt",
    ],
)
def test_export_sdks_are_forbidden_throughout_runtime(module: str, dependency: str) -> None:
    assert check_sources({module: f"import {dependency}\n"})


@pytest.mark.parametrize(
    "source",
    [
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import onnx\n",
        "from importlib import import_module as load\nload('nvidia.dali')\n",
        "from builtins import __import__ as load\nload('torch')\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import modelopt.onnx\n",
        "from importlib import import_module\nimport_module('modelopt.onnx.autocast')\n",
    ],
)
def test_outer_runtime_export_sdk_type_only_and_dynamic_edges_are_rejected(source: str) -> None:
    assert check_sources({"triton_connector.bootstrap.plugins": source})


def test_runtime_cannot_reach_export_sdks_transitively() -> None:
    assert check_sources({"triton_connector.adapters.inference": "import helpers\n", "helpers": "import onnxruntime\n"})


@pytest.mark.parametrize(
    "dependency",
    [
        "socket",
        "http.client",
        "urllib.request",
        "sqlite3",
        "subprocess",
        "ftplib",
        "smtplib",
        "shutil",
        "tempfile",
        "glob",
        "requests",
        "aiohttp",
        "grpc",
    ],
)
@pytest.mark.parametrize(
    "module", ["triton_contracts.events", "triton_connector.policy.routing", "triton_connector.application.worker"]
)
def test_inner_network_storage_process_modules_are_rejected(module: str, dependency: str) -> None:
    assert check_sources({module: f"import {dependency}\n"})


@pytest.mark.parametrize(
    "source",
    [
        "import socket\nsocket.create_connection(('localhost', 80))\n",
        "from importlib import import_module as load\nload('sqlite3')\n",
        "from builtins import __import__ as load\nload('http.client')\n",
        "import os as operating\noperating.open('file', 0)\n",
        "from os import listdir as listing\nlisting('.')\n",
        "from pathlib import Path\nPath('x').open()\n",
        "from pathlib import Path as P\nP('x').read_bytes()\n",
        "from pathlib import Path\npath = Path('x')\npath.exists()\n",
        "from pathlib import Path\ndef inspect(path: Path):\n    return path.stat()\n",
        "from pathlib import Path\nPath.cwd()\n",
        "import io\nio.open('x')\n",
        "from io import open as opening\nopening('x')\n",
        "import builtins as b\nb.open('x')\n",
        "import asyncio as a\na.open_connection('localhost', 80)\n",
        "from asyncio import create_subprocess_exec as launch\nlaunch('ls')\n",
    ],
)
def test_inner_concrete_effect_calls_are_rejected(source: str) -> None:
    assert check_sources({"triton_connector.application.worker": source})


def test_inner_cannot_reach_effect_modules_transitively() -> None:
    assert check_sources({"triton_contracts.events": "import helpers\n", "helpers": "import socket\n"})


@pytest.mark.parametrize(
    "source",
    [
        "from pathlib import Path\nfrom dataclasses import dataclass\n@dataclass\nclass ImagePath:\n    path: Path\n",
        "import io\nencoded = io.BytesIO(b'image')\n",
        "import os\nfrom typing import Protocol\nclass Source(Protocol):\n    path: os.PathLike[str]\n",
        "from pydantic import BaseModel\nfrom loguru import logger\n",
        "async def run(transport, source):\n    await transport.read(1, 100)\n    await source.open()\n",
    ],
)
def test_value_types_and_injected_port_calls_remain_allowed(source: str) -> None:
    assert not check_sources({"triton_connector.application.worker": source})


def test_bootstrap_plugin_imports_remain_allowed_for_non_export_plugins() -> None:
    assert not check_sources(
        {
            "triton_connector.bootstrap.plugins": (
                "from importlib import import_module\nplugin = import_module(configured_plugin)\n"
            )
        }
    )
    assert not check_sources({"triton_deploy_tools.export.worker": "import torch\nimport nvidia.dali\n"})


@pytest.mark.parametrize(
    "helper",
    [
        "import os\ndef load():\n    return os.listdir('.')\n",
        "from pathlib import Path\ndef load():\n    return Path('x').read_bytes()\n",
        "import io\ndef load():\n    return io.open('x')\n",
    ],
)
def test_inner_cannot_reach_effect_calls_hidden_in_helpers(helper: str) -> None:
    assert check_sources({"triton_connector.policy.routing": "import helpers\n", "helpers": helper})


def test_builtin_fromlist_cannot_hide_dali_namespace_import() -> None:
    assert check_sources({"triton_connector.bootstrap.plugins": "__import__('nvidia', fromlist=['dali'])\n"})


@pytest.mark.parametrize(
    "source",
    [
        "opening = open\nopening('x')\n",
        "import os\nlisting = os.listdir\nlisting('.')\n",
        "import asyncio\nloop = asyncio.get_running_loop()\nloop.create_connection(factory, 'localhost', 80)\n",
        "import asyncio\nasyncio.get_running_loop().create_server(factory, 'localhost', 80)\n",
    ],
)
def test_assigned_effect_aliases_and_asyncio_loop_network_calls_are_rejected(source: str) -> None:
    assert check_sources({"triton_connector.application.worker": source})
