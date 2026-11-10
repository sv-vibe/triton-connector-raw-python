# Infrastructure migration for triton-connector-raw-python

## Why this notice exists

The shared development stands managed by k8s-infra are being removed in one
sitting, and this project's migration is delayed. The wipe date is not set.
Tests needing those stands fail when the k8s-infra wipe is carried out (plan
phase P3), until migrated. This project lists no shared stands, so no current
shared-service failure is identified here; its local test deployment must still
move. Shared data is destroyed without backups or imports, and the old helpers,
run tags, registry contract and credentials are retired with the wipe.

## What stops working here

Nothing is identified as consuming the removed shared stands. The migration
instead replaces the project's current dependency lifecycle and endpoint setup:

- `tests/integration/conftest.py` starts an owned host Redis process over a
  temporary Unix socket, rather than consuming the shared Redis stand.
- `tests/integration/test_triton_profiles.py` and `scripts/benchmark_reference.py`
  create and start Docker containers with dynamically assigned loopback ports
  for Triton's ports 8000, 8001 and 8002.
- `examples/worker.yaml` and `examples/performance.yaml` assume localhost Redis
  on port 6379; the worker example also uses Triton ports 8001 and 8002.
- `packages/triton-connector/src/triton_connector/bootstrap/config.py` defaults
  Redis to localhost, while `packages/triton-contracts/src/triton_contracts/models.py`
  defaults Triton to `localhost:8001`.
- `packages/triton-deploy-tools/src/triton_deploy_tools/benchmarks/fiftyone_export.py`
  uses the optional FiftyOne integration, which needs a project-owned database.

The plan calls for replacing Docker-run infrastructure and fixed localhost
endpoints; the checked-out launchers currently use Docker create/start and
allocated ports. Searches found no shared registry/helper or Compose dependency.

## What the platform provides afterwards

The platform provides ingress, the local-CA certificate, Docker Desktop's
default `hostpath` storage class, and one exclusive GPU slot without time-slicing.
Request `nvidia.com/gpu: 1` only where a test needs it. The certificate covers
single-label hosts directly under `k8s.docker.internal`, not deeper names.
Wildcard lookup may be added after proof in P4; until then, and if P4 fails,
use `kubectl port-forward`. Fresh dedicated ClearML and FiftyOne MongoDB are
not available to current workloads; no project receives a bundle at the start.

## Namespace lifetime

The sweeper deletes every namespace outside k8s-infra's protected list at
48 hours after creation, even while active, with no renewal. It also deletes
namespaces created before a PC or Docker Desktop restart. It runs every
30 minutes. Missing `ResourceQuota` is reported but gives no exemption and is
not itself a deletion trigger. Deletion depends on age or restart, with or
without quota. Arming follows the plan's restart proofs and owner gate.
The sweeper manages Kubernetes namespaces, not Docker or host processes.

## Migration rules

1. Deploy test infrastructure into this project's own namespaces, using its own
   manifests or chart and its own teardown.
2. Use a distinct prefix such as `triton-it-<id>`. Never reuse protected names:
   `clearml`, `mongodb`, `ingress-nginx`, `infra-janitor`, `default`, or `kube-*`.
3. Every namespace created by this project must carry a project-chosen
   `ResourceQuota`; migration is incomplete without it and the sweeper report is
   the check. Add a `LimitRange` too, because CPU or memory quotas reject pods
   that set no requests.
4. Omit `storageClassName` or use the default. Prefer `emptyDir` for disposable
   data. Remove references to `local-path` and `/mnt/wsl/data/k8s-volumes`.
5. Runs must finish within 48 hours or before a restart removes the namespace.
   Tooling must recreate missing namespaces.
6. No current workload uses dedicated ClearML or FiftyOne. Deploy the project's
   own ClearML and its own FiftyOne database wherever needed. Dedicated services
   require an owner-issued bundle file, and the owner issues none at the start.
7. Request `nvidia.com/gpu: 1` only where a test needs it; there is one slot.
8. Remove `INFRA_RUN_TAG`, `INFRA_PROJECT`, `K8S_INFRA_SKILL_DIR`,
   `INFRA_REGISTRY`, and calls to `infra.py`, `clearml.py`, `mongodb.py`,
   `cvat.py`, `lakefs.py`, and `postgres.py` from code, skills and shell profiles.
9. After P4 proves wildcard lookup, a single-label host directly under
   `k8s.docker.internal` on this project's own Ingress uses the platform
   certificate. Until then, and if P4 fails, use `kubectl port-forward`.

## Required outcome and project workflow

Deploy Triton and Redis test dependencies in this project's own namespace with
its own quota, lifecycle and teardown, replacing Docker launchers and fixed
localhost assumptions. Deploy a private FiftyOne database wherever needed.
Real benchmark and GPU execution remain outside this migration plan's scope.
The repository decides how to build its deployment.

Use the architecture planning and acceptance workflow identified in `AGENTS.md`:
`docs/plans/bootstrap` holds its implementation plan and ledger, and
`docs/quality.md` defines verification. Validate planning before implementation,
then verify actual diffs, packaging, documentation and applicable tests with
fresh independent review. Complete the configured prek pipeline with `SKIP`
unset after the final migration commit, and distinguish live evidence from
portable checks and skipped GPU acceptance.

## Done when

The project owner has been told it has moved, its test dependencies use its own
namespaces, and the sweeper report shows those namespaces carrying a quota.
Then delete this file.

Source plan: `/mnt/wsl/data/nkt/k8s-infra/docs/plans/2026-11-09-managed-infrastructure-reset.md`.
