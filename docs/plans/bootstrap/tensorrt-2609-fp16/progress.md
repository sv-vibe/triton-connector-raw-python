# TensorRT 26.09 FP16 execution ledger

Current outcome: accepted under the user-authorized numerical tolerance amendment below; original experiment entries remain historical evidence.

- User approved the plan and requested implementation; native TensorRT only, existing frozen limits, mixed precision allowed.
- Starting revision: `3f58b3a`; clean `feat/bootstrap` checkout. The existing task checkout and root uv environment are retained; no other working changes require isolation.
- Planning evidence: runner rejection of an FP16-labelled TensorRT model with FP32 I/O reproduced. Relevant baseline: 85 tests passed. Cached 26.09 contains TensorRT 11.3 libraries/trtexec but lacks Python TensorRT/ModelOpt bindings. Historical exports used Ultralytics 8.4.32 and ONNX; its TensorRT helper uses removed APIs.
- Workflow ruling: preserve the native bootstrap plan/ledger process rather than introducing another framework. Export and worker implementations have disjoint ownership; parent owns integration and acceptance.
- Tasks: architecture planning in progress; export, worker wiring, reference integration, GPU qualification, verification, review and commit pending.

## Integration checkpoint

- Architecture plan validated before code edits. Delegates `trt_export` (requested gpt-6.1-sol/high) and `worker_io` (requested gpt-6.1-sol/medium) implemented disjoint exporter/worker changes; runtime settings are not independently observable. Parent inspected results and integrated reference validation.
- Regression-first evidence includes wrong computational/I/O precision conflation, forbidden ModelOpt imports, directory calibration, manifest tampering and TensorRT runtime lifetime. Parent initial quality runner passed with 767 portable tests, four existing native-reference fixture skips, and 63 explicit integration/GPU deselections. The final lifetime regression increases this count and requires final verification.
- Root lock resolved after declaring the real incompatibility between the optional TensorRT11 build extra and the 25.03 client extra. No existing source-model environment changed.
- Task-owned 26.09 build container provisioned with TensorRT11.3.0.99 and ModelOpt0.46.0; server containers use the unchanged cached image. Captured all 500 calibration tensors from real DALI. Initial capture requested one output but DALI requires all four; corrected capture completed with recorded identities.
- Export/worker/source changes remain uncommitted pending native qualification, final gates and fresh review.

## Native build checkpoint

- Integrated parent quality checks passed: 768 portable tests, four unchanged missing legacy fixture skips and 63 explicit integration/GPU deselections. All three distributions built; isolated wheel imports, generated mixed-I/O resources and CLI smoke passed without optional export SDKs.
- Real 26.09 checks: 14 passed initially, with the Redis case skipped because its executable was not selected; the retained task-local Redis runtime plus its library path enabled the missing case (1 passed). Real 25.03 with matching client: 15 passed, no skips. An intermediate Redis attempt lacked its local shared library and failed; the successful rerun supersedes it.
- Builder imports initially failed because replacing the image's Python path hid bundled packages. The task-owned retry preserves that path; no serving image or shared environment was modified.
- Execution adjustment before numerical results: ModelOpt 0.46 retains every intermediate activation across all calibration batches before aggregating statistics. The 500-input conversion was stopped as its memory grew. Conversion statistics now use the fixed first 64 inputs from the original 500-image calibration partition, identically for all policies. Screening and repeated acceptance still use all 500 images, with the frozen limits unchanged. The 4,500-image holdout remains untouched.
- Fresh read-only review dispatched to `final_review` with requested gpt-6.1-sol/high after parent integration and quality/package checks. Numerical qualification is still pending.

- First independent code review: ship with minor documentation corrections; 235 focused tests passed, four import contracts kept. Parent corrected calibration format/inventory examples and CLI help, checked docs/lint. Numerical acceptance remained pending.
- Native build reached TensorRT compiler after ModelOpt converted 547/575 nodes. Parent found the TensorRT 11 inspector schema migration (separate Datatype and compiler layer types); exporter delegate is adding conservative parsing regression tests before the real inspector report is accepted. This requires renewed parent verification and review.

## Frozen candidate

- Actual TensorRT 11 inspector regression fixed and independently re-reviewed; conservative parser recognizes 85 correlation and two GEMM FP16 arithmetic kernels, excludes generic kgen casts. Parent full quality: 803 passed, four existing fixture skips, 63 integration/GPU deselections; final packages and isolated wheel smoke passed.
- Policy 1 passed three full 500-image screens with identical precision 0.9883679943602397, recall 0.9890652557319224, max matched confidence difference 0.29224520921707153. Engine/artifact hashes and original limits were frozen before any holdout run.
- Native raw batch1/2/16 outputs matched exactly; three shuffled concurrent worker rounds passed frozen final-detection parity, with six measured batch>1 execution increments. One diagnostic metadata string/int mismatch was corrected in the ignored harness and the complete rerun passed.
- The paired 4,500-image operating/AP holdout run started with the frozen engine. No policy tuning is allowed from its results.

- Task-owned builder container removed after retaining original failed-validation manifest, unchanged engine bytes, inspector/source/converted ONNX, calibration files and SDK/image identities. Evaluation servers remain managed by their context lifecycles.

## Original frozen result: qualification unresolved

- Full holdout completed without inference failures or provenance drift. Precision 0.9884208120667327 passes; recall 0.9880444715199512 fails the frozen 0.9883597883597883 minimum. Matched 25,950 of 26,264 baseline detections; 25,959 are required (nine short). Confidence difference 0.03660988807678223 passes. COCO mAP 0.43988363060383606 -> 0.4390827312552087, absolute loss 0.0008008993486273708, passes.
- Qualification validation recomputed parity and identities and returned 1 for the numerical rejection. Independent final evidence review confirmed the unqualified verdict, all three passing calibration repeats, preserved partition/identities, exact native batch outputs and perfect shuffled association. It checked reported AP arithmetic/provenance without rerunning COCO.
- No limits were relaxed and no additional policy was selected using the revealed holdout. A new independent final population is needed for further unbiased policy qualification.
- Architecture acceptance correctly fails on the qualification check. Code/functional checks and independent code review pass; this does not override numerical acceptance. Changes remain uncommitted under the required-check workflow. No tags, pushes, deployment or package publication occurred.
- Verified cleanup: task builder absent, no task performance/bootstrap GPU containers remain. Retained raw evidence is intentional. Final documentation/link and diff-whitespace checks passed.

## User-authorized acceptance amendment

- User requested less strict checks and treating the observed drop as resolved. Architecture plan updated and validated before the amendment. Added a dedicated 26.09 native FP16 example using the existing per-precision configuration interface, with precision/recall floors 0.985 and all other limits/integrity checks unchanged. No application module, import contract or serving behavior changed in this amendment.
- Six new regression cases failed first for the missing example, then passed: inclusive 0.985 precision/recall acceptance, rejection at 0.98, strict default preservation, and rejection of missing/failed images.
- `revised_acceptance.py` exited 0 after recomputing all three 500-image comparisons and the full 4,500-image comparison, validating retained hashes, populations, manifest/source/engine, prediction coverage and operating/AP provenance. Original reports and failed frozen summary remain unchanged. AP scores are retained official results, not a fresh evaluator run. The separate revised result explicitly records that the criterion changed after results were known.
- Final parent quality rerun passed: 809 tests, four unchanged legacy fixture skips, 63 integration/GPU deselections; formatting, lint, strict typing, Vulture, import/architecture, lock and docs checks passed. Initial test-format/lint findings were corrected. Existing successful real-GPU and wheel evidence remains applicable to unchanged implementation code. Fresh independent amendment review and final architecture acceptance precede the task-scoped commit.
- Fresh reviewer `/root/acceptance_review` (requested gpt-6.1-sol/high; runtime settings unobservable) returned ship with no findings. Independently rehashed all four reports and recomputed original/revised parity; 42 reference-runner and 159 architecture tests passed, all four import contracts kept. Reviewed complete accumulated scope against prior implementation reviews and current evidence; no dependency/effect changes or unrelated exclusions.
- Final architecture acceptance exited 0 under the user-amended criterion. Required verification, documentation and review are complete. This task is delivered in a Conventional Commit; no tag, push, deployment or publication is authorized by this workflow. Existing raw evidence remains intentionally retained and no new services were started for this amendment.
