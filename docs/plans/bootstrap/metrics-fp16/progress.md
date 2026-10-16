# Router metrics and FP16 evaluation ledger

- Initial revision: `9403420`; branch `feat/bootstrap`; tracked and untracked working tree clean.
- User approved the implementation plan, complete runtime catalog, opt-in FP16 thresholds, annotated COCO evaluation and maximum 0.005 absolute mAP loss.
- Ruling: continue in the supplied clean checkout — native workflow and prior work use it, with no unrelated changes requiring isolation.
- Parent owns integration, environment, evidence, root dependency/configuration changes and acceptance. Metrics and evaluation implementation streams have disjoint ownership and may run concurrently under the approved plan.
- Original checkpoint hash was verified against prior evidence. Historical temporary model exports, images and raw reports are absent; reproduce into task-owned storage without changing the source repository.
- Planning gate: passed before implementation using the shared validator. Implementation, live verification, independent review, acceptance and commit: pending.
- Native agents `router_metrics` and `fp16_tooling` requested with gpt-6.1-sol/high, isolated briefs and disjoint ownership; parent retains environment/integration. Runtime settings are not independently observable.
- Implemented shared router recorder injection, complete generated catalog and source drift checks, precision overrides, parity-only execution, official COCO evaluation and frozen calibration/acceptance helpers. Parent integrated optional evaluator dependencies, architecture boundaries and real Redis router publication coverage.
- A bounded `fp16_diagnosis` investigation reproduced score-tie and NMS-IoU-boundary survivor changes. Direct preprocessing/raw/NMS/rescale captures did not demonstrate an implementation defect; numerical and NMS behavior remain unchanged.
- Completed three calibration repetitions on each supported server profile, with identical outcomes within each profile and matching immutable server image identities. Frozen limits were written before held-out execution; held-out evidence cannot widen them.
- Parent quality, compatibility suites, Redis integration and wheel smoke verification ran. Final verification will include review corrections and both live profiles; detailed commands/results belong in the dated evidence record.
- Fresh read-only `independent_review` (requested gpt-6.1-sol/high) found two acceptance provenance gaps: malformed held-out digest values and missing AP-to-operating artifact binding. Routed fixes and negative tests to the evaluation owner; fresh review and architecture acceptance remain pending.
- Both review findings were fixed and regression verified. Final parent quality passes with 694 portable tests; compatibility checks, 12 real Redis tests, all 30 GPU tests and rebuilt installed wheels pass. Four existing native-reference fixture skips remain explicit limitations.
- All held-out prediction passes completed on both profiles. Profile 25.03 passes frozen parity and AP loss; 26.09 passes AP loss but fails frozen recall. No recalibration or cross-profile preset was shipped. Complete results and artifact hashes are in [dated evidence](../../../evidence/2026-10-16-metrics-fp16-verification.md).
- Fresh `final_review` returned `ship`, no findings, and independently verified all 74 raw-artifact hashes. Parent reconciled the actual diff and check results in the architecture record. Task-owned services and temporary test environments were cleaned up; raw evidence remains retained.
- Completion uses a task-scoped Conventional Commit after the architecture acceptance and final documentation gates. No tag, push, package publication or deployment is performed.
- Architecture acceptance validator and final quick quality/documentation checks passed after reconciliation.
