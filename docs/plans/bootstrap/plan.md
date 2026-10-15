# Redis–Triton workspace implementation

Approved in conversation on 2026-10-15. This is the execution record for that plan.

## Contract

Python 3.12+, uv workspace: triton-connector-raw-python (`triton_connector`), triton-deploy-tools (`triton_deploy_tools`), lightweight triton-contracts (`triton_contracts`). Raw asyncio; no typed_flow dependency. JPEG bytes or filesystem input; server-side DALI; Triton 26.09 and 25.03 profiles. Custom events implement structural protocols. Latest side-stream state determines one or more models. One MessagePack output contains byte-identical original Redis fields and combined predictions/errors. Metrics use exactly component / measure / ts / value.

Priority is per process: last 30 seconds equal priority FIFO, older newest first. Defaults: 30 minutes maximum waiting since Redis enqueue, 100,000 queued references, bounded concurrent requests. No five-minute expiry. Evict expired then oldest inputs and emit skipped outcomes. Preserve inputs until atomic publication and acknowledgment. Owner leases protect pending recovery.

Migrate all model/deployment tooling and tests from the inspected earlier connector without changing source repositories. Preserve export, DALI/NMS/rescale, classification, inference, comparison, visualization, benchmarking and stream utilities. Heavy SDKs are optional and never required by the worker. Runtime/tool dependencies point toward shared contracts.

## Work and dependencies

1. Parent: initialize package/tool configuration, shared contracts and this architecture record.
2. Runtime agent: scheduler/routing policy and application orchestration, with behavior tests.
3. Deployment agent: migrate model tools, supporting algorithms/templates/tests and migration inventory.
4. Adapter agent: Redis transport/recovery/atomic commits, Triton inference and metrics adapters, with tests.
5. Parent: configuration, composition, CLI, documentation, architecture checks and integration.
6. Parent verification, fresh independent review, fixes, acceptance reconciliation, task-scoped Conventional Commit.

Steps 2–4 run concurrently only after shared interfaces exist. They have disjoint write ownership. The approved parallel plan governs execution; do not impose a serial implementation workflow.

## Architecture

See [architecture.json](architecture.json). Contracts are pure. Policy depends on contracts; application depends on ports/policy; adapters own network/filesystem effects; bootstrap composes dependencies. Deployment tools may use public runtime APIs for pipeline tests, but runtime never imports tools. Enforce external, transitive, type-only and dynamic edges, plus forbidden-edge negative cases.

## Acceptance

Ruff ALL with documented narrow exceptions, strict mypy/Pyright, Vulture, lock consistency, import contracts and negative tests; unit and real Redis integration; real GPU/DALI checks for both profiles where available; wheel installation outside source; docs checks; fresh independent review. Unavailable required integration is an acceptance gap, never a pass. Record commands/results in dated evidence. No deployment, tags, pushes or package publication. Commit only when applicable gates pass.
