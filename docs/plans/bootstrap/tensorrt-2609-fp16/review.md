# Independent review record

Date: 2026-10-16. Reviewer: native agent `/root/final_review`, fresh context, requested `gpt-6.1-sol` / high effort. Runtime model/effort were not independently observable. The reviewer had no write ownership and performed no GPU or shared-service operations.

## Initial integrated review

Verdict: ship for code, with minor documentation corrections; numerical qualification pending. Reviewed all tracked and untracked task changes after parent quality/package verification. Ran 235 focused tests; four import contracts kept; architecture/docs/diff checks passed.

Findings: unsupported `.npy` example/help and calibration-data wording. Parent corrected supported formats to NPZ/Polygraphy JSON/NPZ directory, distinguished retained hash inventory from externally preserved tensors, and documented the stricter evidence requirement for legacy TensorRT engines in the reference runner. Focused CLI tests, lint and docs checks passed.

## Actual TensorRT 11 schema correction

The parent subsequently found that the initial parser only supported old inspector dtype fields/types. The real engine compiled but failed precision-evidence validation. The implementation delegate added split-field/conflict tests and a three-layer excerpt of the real TensorRT 11 report, with conservative handling of `correlation`/`gemm` FP16 XMMA tactics. Generic casts and `kgen` kernels remain excluded.

After parent integration and the complete 803-test quality run, the reviewer rechecked the final parser, tests, fixture and documentation. Verdict: ship for code; no remaining findings. Seventy focused tests passed. Every fixture layer matched the actual retained report. Independent manifest validation identified 87 FP16 arithmetic layers and preserved engine digest `de3df5e0749a950c8770a5de78b39b54edb490f3fd0c9be04a2e75005e685cfe`, FP32 tensor I/O and profile capacity 1–16. The reviewer also inspected final wheel smoke and quality evidence.

## Reconciliation

The complete task-owned diff affects deployment export/conversion, worker generation, optional dependency declarations, reference orchestration, executable import contracts, regression fixtures/tests, and documentation/evidence. Contracts, runtime policy/application/adapters/bootstrap and shared infrastructure are unchanged. Optional TensorRT/ModelOpt effects remain in deployment tools; reference service effects remain task-owned and runtime imports use the public API. No unrelated working-tree changes were present at task start or excluded from this review.

Native load/batching, repeated calibration and held-out operating/AP results remain a separate acceptance requirement until their final evidence is reconciled below.

## Final evidence review

The same independent reviewer examined the completed frozen experiment and independently recomputed the three calibration parity results and held-out match counts. Final verdict: **unqualified**, with the prior code review verdict unchanged and no evidence discrepancies. It verified report/selection/engine/manifest hashes, unchanged limits, lexical calibration partition, disjoint final population, complete predictions, identical selected artifacts/environment and operating/AP provenance. Selection was frozen at 15:18:17 UTC before held-out execution began at 15:20:23 UTC.

Held-out recall is 25,950/26,264 = 0.9880444715199512; at least 25,959 matches are required, leaving a deficit of nine. Precision/confidence and the reported 0.0008008993486273708 mAP-loss gate pass. AP was checked through retained reports, arithmetic and provenance; the reviewer did not rerun official COCO evaluation. Native batches 1/2/16 matched exactly; three shuffled rounds had perfect association/parity and six additional batch>1 executions.

The reviewer confirmed that selecting policies 2/3 against the now-observed holdout would violate the freeze procedure. The numerical gate remains failed and changes remain uncommitted, consistent with the required-check workflow. Architecture acceptance is not claimed.

## User-authorized acceptance amendment review

After the user's explicit instruction to relax checks and treat the issue as resolved, fresh independent reviewer `/root/acceptance_review` reviewed the amended configuration, tests, plan, evidence and integration with the previously reviewed implementation. Requested `gpt-6.1-sol` / high effort; runtime settings were not independently observable. No write ownership or further delegation. Verdict: **ship**, no findings.

The reviewer ran 42 reference-runner tests and 159 architecture tests; four import contracts, architecture/docs scripts, plan-record validation and diff whitespace checks passed. It independently rehashed the original summary, revised configuration and all four prediction reports, then recomputed original and revised parity for all three 500-image comparisons and the 4,500-image comparison. Original held-out recall still fails; amended comparisons all pass and exactly match the separate revised acceptance artifact. It inspected the parent full quality result (809 passed, four existing fixture skips, 63 integration/GPU deselections).

Reconciliation: the complete task-owned diff consists of the previously reviewed exporter, worker, reference, SDK/import contracts, dependency lock, fixtures/tests and documentation, plus the new opt-in configuration and six acceptance tests. The amendment changes no module dependencies or effects and preserves strict FP32/integrity checks. Historical frozen failure remains separate from the explicitly post-result operational acceptance. No unrelated changes were excluded. The reviewer did not rerun GPU execution, wheel builds or official COCO evaluation; unchanged implementation retains prior evidence, and AP acceptance uses the retained official results plus the parent's provenance recheck.
