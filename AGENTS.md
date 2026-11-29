# Redis–Triton workspace

Async worker that reads images from Redis Streams, routes them to Triton models (server-side DALI decodes JPEG), and publishes one MessagePack outcome per image. Reference material (protocols, config keys, profiles, benchmarks, operations): [DOCS.md](DOCS.md). User-facing overview in Russian: [README.md](README.md). Use English with the user.

## Layout

- `packages/triton-contracts`: effect-free values, events and structural ports.
- `packages/triton-connector` (distribution `triton-connector-raw-python`): the worker (`policy`, `application`, `adapters`, `bootstrap`), CLI `triton-connector`, public API `triton_connector.api`.
- `packages/triton-deploy-tools`: export, conversion, model-repository generation, inference, comparison, benchmarks; heavy SDKs behind extras. `migration_inventory.json` is provenance data for the migrated sources.
- `scripts/`: `check_quality.py` (gate runner), `check_architecture.py` (AST import rules), `check_docs.py` (Markdown link/anchor checker), `benchmark_reference.py` (reference performance runner).
- `tests/`: architecture, reference-runner and evaluation tests; `tests/integration` needs real services/GPU. Package tests live in `packages/*/tests`.
- `examples/`: worker, performance and reference benchmark configs.

## Environment

- uv workspace, Python 3.12+ (`.python-version`). Install: `uv sync --dev --extra triton-26-09` or `uv sync --dev --extra triton-25-03`.
- Never install `triton-25-03` with `triton-26-09`, nor `triton-25-03` with deploy-tools `tensorrt11`; `pyproject.toml` declares both as uv conflicts. The 25.03 client needs Python 3.12 and NumPy 1.x.
- Run tools through the root environment (`uv run --no-sync ...` once synced).

## Checks

There are no git hooks. Run checks directly from the repo root:

- Full gate: `uv run --no-sync python scripts/check_quality.py` (lock, format, ruff, mypy, pyright, vulture, import-linter, architecture checker and tests, portable tests, docs links). `--list` shows commands, `--only <name>` selects, `--quick` runs the fast subset.
- Format: `uv run --no-sync ruff format --check .` (apply with `uv run --no-sync ruff format .`; commit formatting separately).
- Lint: `uv run --no-sync ruff check .`
- Types: `uv run --no-sync mypy packages scripts` and `uv run --no-sync pyright packages scripts`
- Dead code: `uv run --no-sync vulture packages scripts --min-confidence 80`
- Imports and architecture: `uv run --no-sync lint-imports` and `uv run --no-sync python scripts/check_architecture.py`
- Lock: `uv lock --check`
- Docs links: `uv run --no-sync python scripts/check_docs.py` (every tracked `*.md`; fix inbound links when moving or deleting a doc).
- Tests: `uv run --no-sync pytest -q` (default addopts deselect `integration` and `gpu`).
- Packaging: `uv build --all-packages`, then validate wheels in an isolated env outside the tree (CLI help, bundled templates).
- Service suites, only with task-owned services: `uv run pytest tests/integration/test_adapters_redis.py -m integration` (owned `redis-server` on a temp Unix socket; `REDIS_SERVER` overrides the binary); `RUN_TRITON_GPU=1 uv run pytest tests/integration/test_triton_profiles.py -m gpu` (Docker + NVIDIA).

## Language standards

- Never use `from __future__ import annotations`; keep syntax valid for the declared Python floor.
- Ruff selects ALL; project-wide ignores are only COM812, ISC001, D203, D213, EM, TRY003, CPY001. Every inline suppression names its rule and carries a reason. Apply lint fixes before formatting.
- Strict mypy and strict Pyright on `packages` and `scripts`. Never weaken whole-file or global checking for an integration; narrow untyped SDKs at adapters and scope overrides to the affected modules (`tritonclient.*`, `msgpack.*` today). Prefer stubs over `ignore_missing_imports` or `Any`.
- Explicit typing and typed attribute access; dynamic access only for opaque SDK objects, with a comment.
- Pydantic for configuration, Loguru for diagnostics, pytest (+ pytest-asyncio, hypothesis) for tests.
- Catch specific exceptions at a boundary that can handle them; chain the cause when translating; never swallow unexpected failures.
- Preserve public imports, CLI output and exit codes, config precedence and serialized formats.
- Change dependencies with `uv add`/`uv remove` in the right group or extra; inspect the lock diff; never `uv lock --upgrade` to repair a lock. `uv sync` is exact and must select the needed extras.
- Removals and simplifications need traced consumers and a stated acceptance check; leave dependency pins intact.

## Architecture boundaries

- Layers point inward: `bootstrap` -> `adapters` -> `application` -> `policy` -> `triton_contracts`. Contracts are effect-free; policy owns scheduling, immutable routing state and bounded metric aggregation; application orchestrates through injected ports; adapters own Redis, Triton gRPC, HTTP, filesystem and observability effects; bootstrap owns config validation, trusted extension loading, client lifecycle and shutdown.
- Runtime packages never import `triton_deploy_tools`, `typed_flow`, Torch or model-export code. Export/visualization SDKs (Ultralytics, ONNX, FiftyOne, DALI, TensorRT, ModelOpt, pycocotools) belong only to deploy tools. A default worker install must not pull Torch, Ultralytics or FiftyOne.
- Inner modules (`triton_contracts`, `policy`, `application`) import no infrastructure SDKs and perform no direct filesystem effects. `pyproject.toml` import-linter contracts and `scripts/check_architecture.py` enforce this; extend them, never relax them.
- Deploy tools depend only on contracts and the public outcome API.
- Built-in metric definitions live in `policy/metric_catalog.py`; emitters reference `catalog.NAME.measure` or `catalog.NAME.resolve(value)`. Metric records carry exactly `component`, `measure`, `ts`, `value`.

## Binding decisions

- Client requests stay single-image (one encoded image per request, unbatched public ensemble). Only Triton batches, via dynamic batching on the inner inference model. Never add a client batch API or aggregation timer; Redis pipelining is for telemetry only.
- Generated DALI JPEG input is physical `[1,N]` with `max_batch_size=0`, declared as manifest `input_shape: [1,-1]`; rank-one input crashes Triton 26.09.
- Publication is atomic (Lua: check session and owner, write outcome, XACK); inference may repeat after a crash. Recovery claims pending work only when the owner's lease is absent, never on idle time alone.
- Never delete or trim pending input payloads; the worker never trims streams. Redis Cluster requires input, output and lease keys in one hash slot.
- Strict parity defaults are never weakened globally; FP16 relaxations are per precision through `ReferenceConfig.parity_by_precision`. An FP16 candidate that fails parity is never selected.
- Freeze calibration limits before viewing held-out results; a failed held-out test stays a rejection. Never relax thresholds after seeing results without explicit owner approval.
- Configured batch sizes are not batching evidence; before/after Triton `batch_stats` on the inner model are. No speedup claim without paired baseline/finalist confirmation (30 s warmup + 3 x 60 s).
- Model export preserves user checkpoints; local parity tests never download weights.

## Delivery

- Issues, specs and plans live in GitHub Issues in `BuckanovNikita/triton-connector-raw-python`. Search open and closed issues before creating; link issues and PRs both ways. Imported issues retain `SIP-NN` for historical search.
- Open stages are exactly one of `stage: Triage`, `stage: Backlog`, `stage: Todo`, `stage: In Progress`, and `stage: In Review`. Triage roles map to stages: `needs-triage` → `stage: Triage`, `needs-info` → `stage: Backlog`, `ready-for-agent` → `stage: Todo`, and `ready-for-human` → `stage: Triage` plus the `ready-for-human` label. `wontfix` closes as not planned with the `wontfix` label. Use one category label (`bug` or `enhancement`) per issue.
- Set `stage: In Progress` when starting and `stage: In Review` when implementation and selected verification are ready. Close as completed only after the merged PR reaches `main` and acceptance criteria hold; record the checks actually run in the issue.
- Ticket description: outcome, scope, plan where needed, acceptance checklist, selected verification. Features are parent issues with sub-issues; blocking uses GitHub blocked-by links where available, or qualified issue URLs, and a ready label never overrides an open blocker. Start dependent work only once its prerequisite is verified on the base branch; merges still follow the dependency order.
- An issue at `stage: In Review` whose PR has merged: check acceptance, then close as completed. Confirm a GitHub check or branch protection exists before relying on it.
- Work on a task branch named with the local GitHub issue number (`123`); PR title carries `#123`, and the PR body lists every included issue. Use `Closes #123` in the PR body for each local issue it completes; a draft PR may hold incomplete work. Agents push the task branch and open a PR against `main` in GitHub `BuckanovNikita/triton-connector-raw-python`; humans merge.
- Never push `main` or merge into it locally. No automatic tags, releases or deployments.
- Before marking a PR ready, run the full gate on the final committed content; repeat after any auto-fix until it passes unchanged.

## Pitfalls

- `scripts/check_docs.py` scans every `*.md`; a deleted or renamed heading breaks inbound anchors.
- A skipped or deselected GPU/profile test is an acceptance gap, not a pass; a passing run that skipped required assets proves nothing about them.
- Cold 25.03 graphs are slow on the first request; integration fixtures use a longer inference timeout while production keeps the configurable default. Do not change production defaults to fit a test.
- Config validation builds extensions without clients; extension factories must be side-effect free.
- Trimming a side stream's only update for a key loses that key on restart.
- Use only task-owned integration services; never commandeer shared Redis, Triton or GPU workloads.
- Test infrastructure is moving from local Docker launchers to the shared local Kubernetes cluster; its operating guide is the AGENTS.md and DOCS.md of the k8s-infra repository. Use own namespaces (prefix such as `triton-it-<id>`), never protected ones (`clearml`, `mongodb`, `ingress-nginx`, `infra-janitor`, `default`, `kube-*`). Every own namespace carries a `ResourceQuota` (the sweeper report is the check) and a `LimitRange` (CPU/memory quotas reject pods without requests). Default storage class or `emptyDir`; `kubectl port-forward` for host access; deploy a private FiftyOne database where needed. The cluster has one GPU slot: request `nvidia.com/gpu: 1` only where a test needs it. Namespaces are swept 48 h after creation or on a restart, so tooling must recreate them.
- Open migration (done when Triton/Redis test dependencies run in own quota-carrying namespaces instead of Docker launchers and fixed localhost endpoints, and the owner is told): track it in GitHub Issues before starting.

## Working agreement
- At the start of work, state the worktree path, the current branch and its relation to the default branch; say when remote refs were not fetched.
- Inspect existing and staged changes before editing. Preserve unrelated work and local overrides; stage only task-owned paths and inspect the staged diff.
- Report what each executed check establishes and what remains unverified; distinguish mocked checks, live outcomes and historical evidence. Clean up task-owned processes and temporary resources.
- Tests must exercise product code, never project tooling.
- Changes to behavior, interfaces, dependencies, security or operational policy need a fresh independent review after integration and verification. Small wording edits may be self-reviewed.
- Split large work into independent delegated tasks with explicit write ownership and acceptance evidence; delegated agents do not delegate further.
- Use Conventional Commits. Commit automatic formatting separately from logic. Local commits within the task scope need no approval.
- README.md is Russian; AGENTS.md and DOCS.md are English. Keep observed counts, timings and deployment status out of both files.
- Keep machine-specific paths, endpoints and settings in local configuration, not in these files.
