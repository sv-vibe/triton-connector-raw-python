"""Run the workspace's read-only quality gates without changing its environment."""

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Check:
    """One named, reviewable verification command."""

    name: str
    command: tuple[str, ...]
    quick: bool = False


def checks() -> tuple[Check, ...]:
    """Return authoritative portable checks; GPU and services remain explicit."""
    uv = ("uv", "run", "--no-sync")
    return (
        Check("format", (*uv, "ruff", "format", "--check", "."), quick=True),
        Check("ruff", (*uv, "ruff", "check", "."), quick=True),
        Check("mypy", (*uv, "mypy", "packages", "scripts")),
        Check("pyright", (*uv, "pyright", "packages", "scripts")),
        Check("vulture", (*uv, "vulture", "packages", "scripts", "--min-confidence", "80")),
        Check("imports", (*uv, "lint-imports")),
        Check("architecture", (*uv, "python", "scripts/check_architecture.py"), quick=True),
        Check("architecture-tests", (*uv, "pytest", "tests/architecture", "-q")),
        Check("tests", (*uv, "pytest", "-q")),
        Check("lock", ("uv", "lock", "--check"), quick=True),
        Check("docs", (*uv, "python", "scripts/check_docs.py"), quick=True),
        Check("metrics-catalog", (*uv, "python", "scripts/check_metrics_catalog.py"), quick=True),
    )


def main() -> int:
    """Run every selected check, preserve all failures and return a failing status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="Run read-only formatting, lint, architecture, lock and docs"
    )
    parser.add_argument("--only", action="append", choices=[check.name for check in checks()], default=[])
    parser.add_argument("--list", action="store_true", help="Print selected commands without running them")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    failures: list[str] = []
    for check in checks():
        if arguments.quick and not check.quick:
            continue
        if arguments.only and check.name not in arguments.only:
            continue
        print(f"[{check.name}] {' '.join(check.command)}", flush=True)  # noqa: T201 -- Command runner output.
        if arguments.list:
            continue
        try:
            result = subprocess.run(check.command, cwd=root, check=False)  # noqa: S603 -- Fixed commands, no shell.
        except FileNotFoundError as error:
            print(f"[{check.name}] unavailable executable: {error.filename}", flush=True)  # noqa: T201
            failures.append(check.name)
        else:
            if result.returncode:
                failures.append(check.name)
    if failures:
        print(f"Failed checks: {', '.join(failures)}", flush=True)  # noqa: T201 -- Summary preserves every failure.
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
