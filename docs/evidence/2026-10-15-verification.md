# Bootstrap verification — 2026-10-15

Final status: required implementation, verification and independent reviews passed. Earlier sections preserve intermediate checkpoints and failures; the final acceptance section supersedes their pending work.

## Parent checks before review

- `uv run --no-sync python scripts/check_quality.py`: exit 0. Ruff format/ALL, strict mypy (97 source files), Pyright, Vulture, three import-linter contracts, AST scanner, 25 architecture/documentation regressions, 307 portable tests passed; four optional local-weight tests skipped and 35 integration/GPU cases deselected. Lock and local links passed. Subsequent review fixes require another complete run.
- `REDIS_SERVER=<isolated executable> uv run --no-sync pytest tests/integration/test_adapters_redis.py -m integration -q`: isolated Unix-socket Redis integration passed. Following review fixes, ten tests passed, including atomic delivery, live/dead ownership, replay, binary preservation, full worker composition, interrupted replay, concurrent commits and ambiguous commit responses.
- `uv build --all-packages --out-dir <temporary directory>`: all three sdists and wheels built.
- Installed the wheels with dependencies into a separate Python 3.12 virtual environment outside the repository. Both CLIs ran; package locations resolved under site-packages; DALI template resources existed; Torch, Ultralytics and FiftyOne were absent. Final artifacts will be rebuilt after review fixes.
- Config example validated with `triton-connector validate-config --config examples/worker.yaml`.
- Source inventory hashes and clean source checkout verified by the migration implementer and independently by the tools reviewer.

## Regression observations

Parent reproduced failures before fixes for cross-endpoint metadata reuse, a hung metadata request ignoring its inference deadline, lost side-state pages after retry, lost pending recovery rows after retry, re-delivery during concurrent acknowledgment, shutdown during stalled bootstrap, extreme producer timestamps escaping the per-image boundary, and Prometheus NaN/Inf/malformed text aborting publication. Focused regressions pass after corresponding fixes.

## Queue measurement

Runtime implementer measured 100,000 mixed recent/older references using `PriorityScheduler` and `MessageRef`, with synthetic clock 2,000,000 ms and capture times `now - index % 60000`. With tracemalloc enabled, enqueue took 2.3112 s and current/peak retained queue memory was 101.57 MiB. With tracing disabled, dispatch took 1.2032 s (~83,110 references/s). Index storage reached zero after drain. A separate 200,000 enqueue churn run took 2.6804 s and retained 100,000 references/400,000 index entries. These are local policy measurements, not Redis/Triton throughput or production sizing claims.

## Independent reviews

See [runtime review](2026-10-15-runtime-review.md) and [tools review](2026-10-15-tools-review.md). Initial reviews requested changes; follow-up verification and final rulings are pending.

## Remaining gates at the initial checkpoint

Real GPU/DALI checks for Triton 25.03 and 26.09; final portable and real Redis checks after all fixes; fresh reviewer rechecks; rebuilt installed artifacts; architecture acceptance reconciliation. Optional real model-weight/export/visualization paths require their SDKs/assets and are not validated by deterministic serving fixtures. CI configuration is prepared and locally checked, not executed on a remote CI service.

## Post-review checkpoints

- Both independent code reviews accepted their corrected scopes; their files preserve the initial findings and rechecks. Parent integrated portable quality run passed 448 tests, four optional local-weight skips and 40 service/GPU deselections before subsequent live-derived DALI changes.
- Live protobuf JSON dimensions are decimal strings; a reproduced adapter failure was fixed by validating and normalizing integer/string dimensions. Parent then added explicit physical JPEG `input_shape` support, reproducing the missing-manifest-field failure before the fix; 24 adapter/config tests, strict mypy/Pyright and Ruff passed. The runtime reviewer independently accepted this follow-up boundary change.
- CI dependency inspection found the old client/Python 3.13 combination cannot resolve binary NumPy dependencies. `uv pip compile --python-version 3.13 --only-binary :all:` with `tritonclient[grpc]==2.56.0` failed with the NumPy <2 constraint and no compatible wheel. The identical Python 3.12 command succeeded with NumPy 1.26.4. CI now tests 25.03 on Python 3.12 and 26.09 on Python 3.12/3.13; this is an explicit compatibility limit, not a skipped failure reported as passing.

## Final parent verification after DALI corrections

- `uv run --no-sync python scripts/check_quality.py`: exit 0. Ruff formatting (153 files) and ALL rules; strict mypy (98 source files); strict Pyright; Vulture; four import-linter contracts; AST enforcement and 131 architecture/documentation tests; lock and documentation checks all passed. Portable result: **467 passed, 4 optional local-weight tests skipped, 48 integration/GPU cases deselected**.
- The same portable suite passed with **467 passed** under Python 3.12/client 2.56.0 and separately Python 3.13/client 2.73.0, with the same explicit skips/deselections. The root Python 3.12/client 2.73.0 environment ran the complete static gate.
- Real Redis regression suite: **10 passed**, exit 0, after final changes.
- Real GPU/DALI profile suites: **18 passed total**, nine against each matching server/client profile, including full Redis composition. See [GPU acceptance and provenance](2026-10-15-gpu-profiles.md).
- Final `uv build --all-packages` produced all three sdists and wheels, exit 0. Reinstalled all three final wheels into a separate Python 3.12 environment outside source. Both installed CLIs passed help checks; imports resolved to site-packages; arbitrary binary outcomes round-tripped; both profiles and both model kinds generated valid scripts/manifests/templates with physical `[1,N]` encoded inputs. Torch, Ultralytics and FiftyOne were absent from that installed base environment.
- Installed the repository's pre-commit hook. The configuration example validates. No source repository modifications were made.

Remaining work at this checkpoint: final tools re-review, evidence/architecture reconciliation and task-scoped commit. No external deployment, tag, push, package publication or remote CI execution is claimed.

## Final-review precision correction

The tools reviewer reproduced a further exact-halfway resize error (T6): for height 909, width 2304, FP32 intermediate arithmetic produced resized height 253/padding 193 instead of the native reference's 252/194. The initial four-shape live corpus did not cover this boundary. Higher-precision geometry and expanded portable/live regression cases are required before final acceptance; preceding successful test results remain dated checkpoints, not a claim that this uncovered case passed.

## Final acceptance

- Final precision-v2 source passed `uv run --no-sync python scripts/check_quality.py`, exit 0: formatting, Ruff ALL, strict mypy/Pyright, Vulture, four import contracts, AST enforcement, 131 architecture/documentation tests, lock and links. Portable suite: **477 passed, 4 optional weight tests skipped, 56 service/GPU cases deselected**.
- The final portable suite also passed **477 tests** with Python 3.12/client 2.56.0 and Python 3.13/client 2.73.0. No skips or deselections are counted as passing tests.
- **10 real Redis regressions passed** after the final runtime changes. Subsequent changes affected only deployment generation and its tests/docs; expanded live suites additionally exercised real Redis composition after those changes.
- **26 expanded real GPU tests passed**, 13 per matching server/client profile, including halfway rounding, pixel/geometry parity, JPEG bytes/files, detection/NMS/classification, side-stream routing, original binary fields, combined outcomes, acknowledgments and application/Triton/Prometheus metrics. [Final GPU evidence](2026-10-15-gpu-profiles.md) includes image identities and generated repository hashes.
- Rebuilt all three sdists/wheels from the final precision-v2 source. Reinstalled and smoke-tested the final wheels outside source: both CLIs, site-packages imports, binary codec, both profiles/kinds and packaged templates passed. Base installation excluded Torch, Ultralytics and FiftyOne.
- Fresh [runtime/architecture review](2026-10-15-runtime-review.md) and [tools/architecture review](2026-10-15-tools-review.md) are accepted; all R1–R6, A1 and T1–T6 findings and the live DOUBLE reduction restriction are resolved. The parent reconciled the complete newly added workspace, including root checks/CI, packages, tests, manifests, examples and documentation; no unrelated changes were excluded or overwritten.
- The source connector remains clean at `3aef6ea5a0e4067250fab670a1afea558f4561bb`. The migration inventory accounts for all 96 source files. Task-owned containers, Redis servers and probe processes are stopped.

Limits: four optional local-weight tests were skipped; pretrained-checkpoint accuracy/export parity, optional heavyweight SDK paths and remote CI execution are not claimed. Deterministic GPU fixtures verify the serving and preprocessing contracts, including the requested two profiles. No external deployment, tag, push or package publication was performed.

Architecture-record acceptance validation exited 0 after final reconciliation; the offline documentation checker also exited 0. Final raw service/check logs were retained in gitignored local artifacts, and their exclusion was verified. Temporary profile/install virtual environments were removed after their checks; the project environment and ordinary package/image caches remain. Parent independently confirmed the task-container label query is empty.
