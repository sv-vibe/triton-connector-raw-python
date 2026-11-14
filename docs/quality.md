# Static checks and verification

Run `uv run python scripts/check_quality.py` from the workspace root. It checks lock consistency, Ruff formatting and ALL rules, strict mypy, strict Pyright, Vulture at 80% confidence, import-linter contracts, the custom architecture checker/negative tests, portable tests and local documentation references. `--list` describes checks; `--only` selects named checks. The 25.03 client requires NumPy 1.x and Python 3.12 for this project. GPU tests require a suitable executor and are separate.

Ruff exceptions are limited to conflicting formatter/docstring rules (`COM812`, `ISC001`, `D203`, `D213`), the established inline-error policy (`EM`, `TRY003`), and absent copyright-header policy (`CPY001`). Tests allow assertions, non-package test directories, test literals and white-box contract assertions. Individual suppressions explain optional dependency imports, opaque SDK types, explicit injection arguments and translated legacy interfaces. Sources are not excluded wholesale from strict typing or lint checks. Tests use runtime assertions; mypy/Pyright focus on package source, and architecture scripts receive separate strict checks.

`pre-commit install` installs the checked-in hooks; hooks are read-only checks and never stage, reset or stash project files themselves. Full checks remain required before completion. Real Redis integration starts an owned server on a temporary Unix socket and tears it down. Set `REDIS_SERVER` when the executable is not on PATH.

Build all distributions with `uv build --all-packages`. Validate wheels in an isolated environment outside the source tree, including CLI help and generated template resources. Default worker installation must not pull Torch, Ultralytics or FiftyOne. Installed artifacts and source-tree tests are separate checks.

A passing test command that skipped required assets is not evidence for those assets. Record dated commands, results, exceptions, GPU/client/image provenance, review findings and unresolved acceptance gaps in `docs/evidence`. Do not put transient counts or performance measurements into evergreen instructions.

The `metrics-catalog` quality gate compares the generated [runtime metric catalog](metrics.md) with code-owned definitions and checks built-in emission coverage. It runs in quick hooks. Tests verify that stale rows, uncatalogued emissions and changed aggregation kinds are rejected; regeneration is explicit through `uv run --no-sync python scripts/check_metrics_catalog.py --write`.

COCO evaluation is an optional deployment-tools capability (`evaluation` extra). The root development environment includes its evaluator for real synthetic annotation tests. Model-weight accuracy acceptance additionally requires paired real predictions, annotation/category provenance and disjoint calibration/validation populations; a portable evaluator test does not establish model accuracy.
