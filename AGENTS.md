# Redis–Triton workspace

Use English with the user. README.md is Russian; other documentation is English.

Use uv, Python 3.12+, Ruff ALL, strict mypy/Pyright, Vulture and executable import contracts. Never use `from __future__ import annotations`. Use Pydantic configuration and Loguru diagnostics. Do not weaken whole-file checking to accommodate a new integration; isolate untyped SDK boundaries.

Contracts are effect-free. Policy owns scheduling/routing decisions. Application uses injected ports. Adapters own Redis, Triton, HTTP and filesystem effects. Bootstrap owns composition and lifecycle. Runtime must never import deployment tools or typed_flow. Optional export/visualization SDKs belong only to deployment tools.

The active implementation plan and ledger are in docs/plans/bootstrap. Validate architecture planning before implementation and acceptance against actual diffs, checks and fresh independent review. Preserve source repositories and others' changes.

Run checks through the root uv environment. Use task-owned integration services only, never commandeer shared infrastructure. GPU/profile skips are acceptance gaps. Before committing, verify packaging, documentation and applicable tests. Without another established release process, finish with a task-scoped Conventional Commit; no automatic tags, pushes, releases or deployment.
