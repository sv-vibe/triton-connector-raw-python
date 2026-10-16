# Execution ledger — docs/plans/bootstrap/plan.md

- Starting state: target directory empty, no Git history or existing changes. Source connector clean at 3aef6ea5a0e4067250fab670a1afea558f4561bb.
- Ruling: initialize in this explicitly requested empty directory on feat/bootstrap; no existing branch or work requires a second worktree.
- Interface review: shared contracts precede runtime/adapters; deployment imports only shared/public APIs; parent alone owns root configuration and shared contracts. No overlapping implementation ownership.
- Scope review: migration preserves tooling capabilities, but does not copy typed_flow or the old execution engine. Read-only sources remain unchanged.
- Task 1: in progress (workspace and shared interfaces).

## Implementation checkpoint — 2026-10-15

- Tasks 1–5 implemented: three-package uv workspace; shared structural protocols; bounded runtime/scheduler/routing; binary Redis/Triton/metrics adapters; migrated tooling; configuration, CLI, public embedding API, docs, pre-commit and CI definitions.
- Tooling source inventory maps every inspected model-tool file and verifies source hashes. The original connector repository remains untouched.
- Scope reconciliation includes root tooling, examples, CI and documentation. Application explicitly depends on Pydantic configuration and Loguru diagnostics; policy aggregation is metric aggregation, while outcome aggregation belongs to application. The architecture record was revalidated in planning phase after reconciliation.
- Parent integration reproduced and fixed metadata-cache cross-endpoint reuse, missing metadata deadline, side-state replay loss after connection failure, and added full composed-worker Redis coverage.
- Initial combined portable quality run passed: formatting, Ruff ALL, strict typing, Vulture, import/AST contracts, negative architecture tests, portable tests, lock and links. Initial wheels built and installed outside the source tree with no heavy optional ML SDKs. These checks will run again after review fixes.
- Task 6 remains in progress. Fresh independent runtime and tools reviews requested changes. Runtime fixes cover interrupted pending scans, concurrent acknowledgments, ambiguous commit replies, startup shutdown, producer timestamp overflow and optional Prometheus values. Tool fixes cover benchmark/E2E correlation and completeness, export cleanup, actual DALI benchmarking and legacy ensemble ranks.
- Real GPU profile checks are in progress using task-owned resources. No profile acceptance is inferred from portable/client tests. Final review, architecture acceptance and commit remain pending.

## Live DALI contract correction — 2026-10-15

- Minimal live 26.09 probes isolated the generated rank-one JPEG input as the failure: a physical `[1,N]` input succeeds for both echo and mixed GPU decoding with Triton batching disabled. This is a tensor-contract correction, not evidence that all unbatched DALI pipelines fail.
- Plan correction: add an explicit full-wire `input_shape` manifest field, preserving flat custom-model defaults; generate `[1,-1]` JPEG inputs and avoid duplicating DALI's TensorList batch axis. Keep final prediction output semantics unchanged. Probe the full graph before selecting internal geometry shapes.
- An exact decoder `affine=False` experiment loads all fixture models on 25.03; expose this as a portable decoder configuration with a compatible default. Live pixel, geometry and full Redis checks remain required after production changes.

## Acceptance checkpoint — 2026-10-15

- Implementation, verification and fresh independent review are complete. Runtime and tools independent reviews accepted the integrated implementation after their recorded fixes.
- Live validation uncovered and corrected DALI physical batch axes, scalar geometry profile differences, affinity configuration, dynamic resize types, floor/antialias parity, exact-half precision and DOUBLE reduction support. The final expanded corpus passed 13 cases on each matching server/client profile.
- Final parent quality gate passed; portable tests passed on all three supported Python/client combinations; real Redis passed; all final distributions rebuilt and installed outside source. Evidence and limitations are in docs/evidence/2026-10-15-verification.md.
- Architecture acceptance is reconciled against the complete task-owned new workspace. Source repositories and shared services remain unchanged. This record is delivered in the task-scoped Conventional Commit that closes task 6; the workflow authorizes no tag, push or deployment.

## Follow-up performance work

The completed bootstrap record remains unchanged. The separately approved performance implementation is tracked in [the performance plan](../performance/plan.md), its [ledger](../performance/progress.md), and its [architecture record](../performance/architecture.json). Client requests remain single-image; inference batching belongs exclusively to Triton.

## Router metrics and FP16 evaluation follow-up

The implementation approved on 2026-10-16 is tracked in [its plan](metrics-fp16/plan.md), [ledger](metrics-fp16/progress.md), and [architecture record](metrics-fp16/architecture.json). Completed history above remains authoritative for the earlier tasks.

## TensorRT 26.09 FP16 follow-up

The native TensorRT follow-up is tracked in [its plan](tensorrt-2609-fp16/plan.md), [ledger](tensorrt-2609-fp16/progress.md), and [architecture record](tensorrt-2609-fp16/architecture.json). Historical ONNX qualification remains unchanged.

Original native TensorRT experiment: implementation and functional verification passed, but the frozen 4,500-image candidate failed recall by nine matches; mAP loss passed. The [dated evidence](../../evidence/2026-10-16-tensorrt-fp16-verification.md) and [task ledger](tensorrt-2609-fp16/progress.md) preserve that decision.

The user subsequently authorized less strict numerical checks and treating the issue as resolved. The native 26.09 FP16 example now opts into a 0.985 precision/recall floor; the same retained predictions pass while all integrity, tensor and mAP checks remain unchanged. This is documented acceptance under an amended tolerance after observing results, not a new blind evaluation.
