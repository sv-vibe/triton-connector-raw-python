# Redis–Triton workspace

Use English with the user. README.md is Russian; other documentation is English.

Use uv, Python 3.12+, Ruff ALL, strict mypy/Pyright, Vulture and executable import contracts. Never use `from __future__ import annotations`. Use Pydantic configuration and Loguru diagnostics. Do not weaken whole-file checking to accommodate a new integration; isolate untyped SDK boundaries.

Contracts are effect-free. Policy owns scheduling/routing decisions. Application uses injected ports. Adapters own Redis, Triton, HTTP and filesystem effects. Bootstrap owns composition and lifecycle. Runtime must never import deployment tools or typed_flow. Optional export/visualization SDKs belong only to deployment tools.

The completed bootstrap plan, its follow-ups and their ledgers are in docs/plans; plan new work in Linear (see Agent skills below). Validate architecture planning before implementation and acceptance against actual diffs, checks and fresh independent review. Preserve source repositories and others' changes.

Run checks through the root uv environment. Use task-owned integration services only, never commandeer shared infrastructure. GPU/profile skips are acceptance gaps. After the final task commit, verify packaging, documentation and applicable tests. Finish with a task-scoped Conventional Commit, push the task branch and deliver it through a PR (see Agent skills below); never push `main`, and make no automatic tags, releases or deployment.

## Agent skills

### Issue tracker

Active issues and plans live in Linear (team `SIP`, project `triton-connector-raw-python`). Delivery is a GitHub PR from a task branch: agents push the branch and open the PR, humans merge. Read [the tracker guidance](docs/agents/issue-tracker.md) before planning, picking up or delivering work.

### Triage labels

Readiness and category roles are Linear labels, separate from lifecycle state. See
[triage labels](docs/agents/triage-labels.md).

## Split commits and final verification

Intermediate task commits may skip explicitly named verification hooks with `SKIP`;
keep commit-message validation enabled. After the last commit, clear `SKIP` and run
`prek run --all-files` through the project environment. Keep applicable manual and
release gates. Inspect auto-fixes and commit mechanical changes separately, then
repeat affected verification until the final committed content passes without changes.
Reuse successful checks while their inputs remain unchanged; do not repeat full
verification before every intermediate commit.
