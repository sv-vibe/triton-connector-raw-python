"""Enforce project boundaries including dynamic and type-only imports."""

import ast
from collections.abc import Mapping
from pathlib import Path

SDK_ROOTS = frozenset({"redis", "tritonclient", "httpx", "cv2", "msgpack", "numpy", "requests", "aiohttp", "grpc"})
EXPORT_SDK_PREFIXES = (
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
)
EFFECT_MODULE_ROOTS = frozenset(
    {
        "socket",
        "http",
        "urllib",
        "sqlite3",
        "subprocess",
        "ftplib",
        "smtplib",
        "imaplib",
        "poplib",
        "ssl",
        "shutil",
        "tempfile",
        "glob",
        "dbm",
        "shelve",
        "multiprocessing",
    }
)
_PATH_TYPES = frozenset({"pathlib.Path", "pathlib.PosixPath", "pathlib.WindowsPath"})
_PATH_EFFECTS = frozenset(
    {
        "open",
        "read_bytes",
        "read_text",
        "write_bytes",
        "write_text",
        "unlink",
        "exists",
        "stat",
        "lstat",
        "is_file",
        "is_dir",
        "is_symlink",
        "is_mount",
        "is_socket",
        "is_fifo",
        "is_block_device",
        "is_char_device",
        "iterdir",
        "glob",
        "rglob",
        "walk",
        "mkdir",
        "rmdir",
        "rename",
        "replace",
        "touch",
        "chmod",
        "lchmod",
        "owner",
        "group",
        "symlink_to",
        "hardlink_to",
        "samefile",
        "resolve",
        "absolute",
        "expanduser",
        "cwd",
        "home",
    }
)
_OS_EFFECTS = frozenset(
    {
        "open",
        "close",
        "read",
        "write",
        "stat",
        "lstat",
        "fstat",
        "listdir",
        "scandir",
        "walk",
        "fwalk",
        "mkdir",
        "makedirs",
        "rmdir",
        "removedirs",
        "remove",
        "unlink",
        "rename",
        "renames",
        "replace",
        "chmod",
        "chown",
        "link",
        "symlink",
        "readlink",
        "truncate",
        "fsync",
        "fdopen",
        "chdir",
        "getcwd",
        "getcwdb",
        "getenv",
        "putenv",
        "unsetenv",
        "system",
        "popen",
        "fork",
        "forkpty",
        "posix_spawn",
        "posix_spawnp",
        "startfile",
    }
)
_OS_PATH_EFFECTS = frozenset(
    {
        "exists",
        "lexists",
        "isfile",
        "isdir",
        "islink",
        "ismount",
        "getatime",
        "getmtime",
        "getctime",
        "getsize",
        "samefile",
        "sameopenfile",
        "realpath",
        "abspath",
        "expanduser",
    }
)
_ASYNC_EFFECTS = frozenset(
    {
        "open_connection",
        "open_unix_connection",
        "start_server",
        "start_unix_server",
        "create_subprocess_exec",
        "create_subprocess_shell",
    }
)

_LOOP_FACTORIES = frozenset({"asyncio.get_running_loop", "asyncio.get_event_loop", "asyncio.new_event_loop"})
_LOOP_EFFECTS = frozenset(
    {
        "create_connection",
        "create_server",
        "create_unix_connection",
        "create_unix_server",
        "create_datagram_endpoint",
        "subprocess_exec",
        "subprocess_shell",
        "connect_read_pipe",
        "connect_write_pipe",
        "sock_connect",
        "sock_accept",
        "sock_recv",
        "sock_recv_into",
        "sock_sendall",
        "sendfile",
    }
)

LEGACY_ROOTS = frozenset({"typed_flow", "triton_redis_connector", "triton_model_tools", "triton_shared_models"})
INNER_PREFIXES = ("triton_contracts", "triton_connector.policy", "triton_connector.application")


def _resolve_name(node: ast.expr, aliases: Mapping[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return f"{_resolve_name(node.value, aliases)}.{node.attr}"
    return ""


def _relative_name(package: str, name: str, level: int) -> str:
    parts = package.split(".")
    if level > len(parts):
        return "<dynamic-infrastructure-import>"
    return ".".join([*parts[: len(parts) - level + 1], name]).rstrip(".")


def _assigned_name(value: ast.expr, aliases: Mapping[str, str]) -> str:
    if isinstance(value, ast.Call) and _resolve_name(value.func, aliases) in _LOOP_FACTORIES:
        return "asyncio.loop"
    return _resolve_name(value, aliases)


def _aliases(tree: ast.AST) -> dict[str, str]:
    aliases = {"__import__": "builtins.__import__", "open": "builtins.open"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.partition(".")[0]] = (
                    alias.name if alias.asname else alias.name.partition(".")[0]
                )
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Assign):
            resolved = _assigned_name(node.value, aliases)
            if resolved:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases[target.id] = resolved
    return aliases


def _call_argument(node: ast.Call, position: int, keyword: str) -> ast.expr | None:
    if len(node.args) > position:
        return node.args[position]
    return next((item.value for item in node.keywords if item.arg == keyword), None)


def _dynamic_target(node: ast.Call, package: str) -> str:
    argument = _call_argument(node, 0, "name")
    if not isinstance(argument, ast.Constant) or not isinstance(argument.value, str):
        return "<dynamic-infrastructure-import>"
    name = argument.value
    if not name.startswith("."):
        return name
    package_argument = _call_argument(node, 1, "package")
    if isinstance(package_argument, ast.Constant) and isinstance(package_argument.value, str):
        package = package_argument.value
    elif not (isinstance(package_argument, ast.Name) and package_argument.id == "__package__"):
        return "<dynamic-infrastructure-import>"
    level = len(name) - len(name.lstrip("."))
    return _relative_name(package, name.lstrip("."), level)


def _imports(module: str, tree: ast.AST, *, is_package: bool) -> set[str]:
    imports: set[str] = set()
    package = module if is_package else module.rpartition(".")[0]
    aliases = _aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = _relative_name(package, node.module or "", node.level) if node.level else node.module or ""
            imports.add(prefix)
            imports.update(f"{prefix}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call) and _resolve_name(node.func, aliases) in {
            "importlib.import_module",
            "builtins.__import__",
        }:
            target = _dynamic_target(node, package)
            imports.add(target)
            if _resolve_name(node.func, aliases) == "builtins.__import__":
                fromlist = _call_argument(node, 3, "fromlist")
                if isinstance(fromlist, (ast.List, ast.Tuple)):
                    imports.update(
                        f"{target}.{name.value}"
                        for name in fromlist.elts
                        if isinstance(name, ast.Constant) and isinstance(name.value, str)
                    )
    return imports


def _forbidden(source: str, dependency: str) -> bool:
    root = dependency.partition(".")[0]
    is_runtime = source.startswith(("triton_connector", "triton_contracts"))
    export_sdk = any(dependency == prefix or dependency.startswith(f"{prefix}.") for prefix in EXPORT_SDK_PREFIXES)
    if root in LEGACY_ROOTS or (is_runtime and (root == "triton_deploy_tools" or export_sdk)):
        return True
    if source.startswith(INNER_PREFIXES) and (
        root in SDK_ROOTS or root in EFFECT_MODULE_ROOTS or dependency.startswith(("<dynamic", "<effectful"))
    ):
        return True
    if source.startswith("triton_contracts") and root == "triton_connector":
        return True
    if source.startswith("triton_connector.policy") and dependency.startswith(
        (
            "triton_connector.application",
            "triton_connector.adapters",
            "triton_connector.bootstrap",
            "triton_connector.api",
        )
    ):
        return True
    if source.startswith("triton_connector.application") and dependency.startswith(
        ("triton_connector.adapters", "triton_connector.bootstrap", "triton_connector.api")
    ):
        return True
    return (
        source.startswith("triton_deploy_tools")
        and dependency.startswith("triton_connector.")
        and not (dependency == "triton_connector.api" or dependency.startswith("triton_connector.api."))
    )


def _path_receiver(node: ast.expr, aliases: Mapping[str, str], path_names: set[str]) -> bool:
    resolved = _resolve_name(node, aliases)
    if resolved in _PATH_TYPES or resolved in path_names:
        return True
    if isinstance(node, ast.Call):
        if _resolve_name(node.func, aliases) in _PATH_TYPES:
            return True
        return isinstance(node.func, ast.Attribute) and _path_receiver(node.func.value, aliases, path_names)
    return isinstance(node, ast.Attribute) and node.attr == "parent" and _path_receiver(node.value, aliases, path_names)


def _path_names(tree: ast.AST, aliases: Mapping[str, str]) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.arg)
            and node.annotation is not None
            and _resolve_name(node.annotation, aliases) in _PATH_TYPES
        ):
            names.add(node.arg)
        elif isinstance(node, ast.AnnAssign) and _resolve_name(node.annotation, aliases) in _PATH_TYPES:
            names.add(_resolve_name(node.target, aliases))
        elif isinstance(node, ast.Assign) and _path_receiver(node.value, aliases, names):
            names.update(_resolve_name(target, aliases) for target in node.targets)
    return names


def _effectful_call(node: ast.Call, aliases: Mapping[str, str], path_names: set[str]) -> bool:
    resolved = _resolve_name(node.func, aliases)
    if resolved in {"builtins.open", "io.open", "io.open_code", "io.FileIO"}:
        return True
    if resolved.startswith("os.") and resolved.removeprefix("os.") in _OS_EFFECTS:
        return True
    if resolved.startswith("os.path.") and resolved.removeprefix("os.path.") in _OS_PATH_EFFECTS:
        return True
    if resolved.startswith("asyncio.") and resolved.removeprefix("asyncio.") in _ASYNC_EFFECTS:
        return True
    if isinstance(node.func, ast.Attribute) and node.func.attr in _LOOP_EFFECTS:
        receiver = node.func.value
        if _resolve_name(receiver, aliases) == "asyncio.loop" or (
            isinstance(receiver, ast.Call) and _resolve_name(receiver.func, aliases) in _LOOP_FACTORIES
        ):
            return True
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr in _PATH_EFFECTS
        and _path_receiver(node.func.value, aliases, path_names)
    )


def _source_violations(module: str, tree: ast.AST) -> list[str]:
    violations: list[str] = []
    aliases = _aliases(tree)
    path_names = _path_names(tree, aliases)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
        ):
            violations.append(f"{module}:{node.lineno}: postponed annotations are prohibited")
        if (
            module.startswith(INNER_PREFIXES)
            and isinstance(node, ast.Call)
            and _effectful_call(node, aliases, path_names)
        ):
            violations.append(f"{module}:{node.lineno}: network/filesystem/process effects belong to adapters")
    return violations


def _graph_violations(graph: Mapping[str, set[str]]) -> list[str]:
    violations: list[str] = []
    for module, edges in graph.items():
        pending = list(edges)
        visited: set[str] = set()
        while pending:
            dependency = pending.pop()
            if dependency in visited:
                continue
            visited.add(dependency)
            if _forbidden(module, dependency):
                violations.append(f"{module} -> {dependency}: forbidden dependency")
            if module.startswith("triton_deploy_tools") and dependency.startswith("triton_connector.api"):
                continue
            target = dependency
            while target and target not in graph:
                target = target.rpartition(".")[0]
            if target:
                pending.extend(graph[target] - visited)
    return violations


def check_sources(sources: Mapping[str, str]) -> list[str]:
    """Return direct/transitive architectural violations in supplied Python sources."""
    graph: dict[str, set[str]] = {}
    violations: list[str] = []
    for source_module, source in sources.items():
        module = source_module.removesuffix(".__init__")
        tree = ast.parse(source, filename=source_module)
        is_package = source_module.endswith(".__init__") or any(name.startswith(f"{module}.") for name in sources)
        graph[module] = _imports(module, tree, is_package=is_package)
        aliases = _aliases(tree)
        path_names = _path_names(tree, aliases)
        if any(isinstance(node, ast.Call) and _effectful_call(node, aliases, path_names) for node in ast.walk(tree)):
            graph[module].add("<effectful-infrastructure-call>")
        violations.extend(_source_violations(module, tree))
    violations.extend(_graph_violations(graph))
    return sorted(set(violations))


def main() -> int:
    """Check all workspace source modules and report actionable violations."""
    root = Path(__file__).resolve().parents[1]
    sources = {
        ".".join(path.relative_to(src).with_suffix("").parts): path.read_text(encoding="utf-8")
        for src in root.glob("packages/*/src")
        for path in src.rglob("*.py")
    }
    violations = check_sources(sources)
    for violation in violations:
        print(violation)  # noqa: T201 - validation command diagnostics
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
