# Independent runtime and architecture review — 2026-10-15

## Scope and verdict

Read-only review of the new contracts and runtime packages, root configuration/CI,
architecture/documentation checkers, and their tests against
`docs/plans/bootstrap/plan.md` and `AGENTS.md`. The repository has no HEAD; all new
files are the implementation baseline. Deployment implementation and real GPU
acceptance are outside this review's detailed scope. No services or network were
used. The reviewer changed only this evidence file and did not delegate.

Initial verdict: **changes required**. The findings below were reported to the
parent during review. Fixes were underway when this initial review was completed;
this document does not substitute a fresh review of the integrated fixes.

## Findings

### R1 — P1: interrupted recovery suppresses undelivered entries

Original location: `packages/triton-connector/src/triton_connector/adapters/redis.py`,
`RedisStreamTransport.recover`, originally line 233 (`_accept(recovered)`).
Each recovered row entered `_delivered` before the complete batch reached Worker.
A retryable Redis failure while fetching a later row discarded the local batch,
but retries skipped previously accepted rows for the rest of the process lifetime.
Those inputs remained pending without producing outcomes until process restart.

Deterministic reproduction used an in-memory Redis protocol stub: XPENDING yielded
1000-0 and 1001-0; fetching 1000-0 succeeded; fetching 1001-0 raised one Redis
ConnectionError. The first call returned no batch, while `_delivered` already held
1000-0. Subsequent recovery calls returned `[]`, `[1001-0]`, `[]`; 1000-0 never
reached the caller. Parent changed recovery to retain a local cursor and call
`_accept` only on successful return. The reviewer inspected that change; fresh
post-integration verification remains required.

### R2 — P1: recovery can replay an entry committed during its pending scan

Location: the same transport's `recover`, own-consumer branch around original
lines 209–217. XPENDING is a snapshot. If another active task commits a later row
while recovery awaits an earlier row's fetch, `commit` removes that later ID from
`_delivered`. Recovery then treats the stale row as unseen own pending and fetches
its retained source with XRANGE, without checking that it is still pending.
Worker can rerun inference for the already completed entry. Before the proposed
idempotent-commit fix, the subsequent false commit result also terminates Worker.

Independent deterministic reproduction, after the R1 fix: mark 1001-0 delivered;
return pending rows 1000-0 and 1001-0; complete `transport.commit(1001-0)` while
fetching 1000-0. `recover(2)` returns both IDs despite 1001-0 having been committed.
Own-consumer recovery needs atomic session/pending ownership verification before
returning a retained payload. Parent was implementing this fix.

### R3 — P2: stop requests do not interrupt startup

Original location: `application/worker.py`, `_startup`, line 180. Startup waited
only for heartbeat or initialization. `request_stop()` during a stalled
state bootstrap therefore never reached the drain deadline. `transport.start()`
was also outside stop supervision.

Independent reproduction supplied a state bootstrap waiting on an unset event,
configured a 0.01-second drain timeout, and requested stop after bootstrap began.
Worker was still pending after 0.05 seconds and needed explicit reviewer
cancellation for cleanup. Parent reports a fix supervising startup operations
against stop requests; it needs fresh independent recheck.

### R4 — P2: a valid integer timestamp can become a persistent poison input

Original locations: `adapters/events.py:98` accepts an arbitrary Python integer;
`application/worker.py:351` converts image age to float before the per-image error
boundary. A 400-digit ASCII timestamp raises OverflowError, terminates Worker,
and produces no outcome/acknowledgment. Restart recovery encounters it again.

Independent reproduction using the existing in-memory application test ports
confirmed `OverflowError: int too large to convert to float` and zero terminal
outcomes. Parent moved age recording inside the per-image boundary and reports a
passing regression; fresh independent recheck remains required.

### R5 — P2: an ambiguous successful commit response falsely loses ownership

Original locations: `adapters/redis.py:273` returned false for Lua result zero;
`application/worker.py:422–423` treated false as OwnershipLost. If Redis executes
XADD/XACK but its reply is lost, retry sees no pending entry and returns zero.
The completed input is safe, but Worker terminates unnecessarily despite retaining
the same valid session lease. The existing real Redis test explicitly expected
false on a duplicate commit, so it did not test the application's retry semantics.

Static evidence confirms this path. No independent lost-response reproduction was
run. Parent independently identified the same issue and proposed treating result
zero as idempotent success after the script verifies the current session. Under
the documented exclusive transport ownership contract, this preserves delivery
without requiring another inference.

### R6 — P2: valid nonfinite Prometheus samples terminate inference

Locations: `adapters/metrics.py:158` and `:209`, plus the finite-value guard in
`policy/metrics.py`. Prometheus permits NaN and infinity; an unobserved summary
quantile may be NaN. Forwarding these to `MetricsAccumulator.gauge` raises
ValueError, which `MetricsPublisher.collect` does not catch. The supervised
publisher failure cancels the worker, violating optional observability isolation.

Independent reproduction used `httpx.MockTransport` with HTTP 200 body
`latency_quantile NaN\n`. `publisher.collect()` raised
`ValueError: metrics must be finite`. Skip/report such values or translate
invalid sampling data to a handled sampling failure. Parent was implementing the
regression and fix.

### A1 — P2: executable boundaries omit stated effect/SDK restrictions

Locations: `scripts/check_architecture.py:7–9`, `:88–115`, `:127–132`, and the root
import-linter contracts. SDK restrictions currently apply only to inner modules;
there is no runtime-wide forbidden export SDK rule. `check_sources` accepts
`import torch` and `import onnx` in a runtime adapter. The import-linter contracts
also do not prohibit those outer-runtime imports. The source-effect checker
additionally accepts `import socket; socket.create_connection(...)` inside shared
contracts, despite the effect-free rule. All three negative snippets returned
an empty violation list; none performed effects.

Actual reviewed runtime source keeps its intended dependency direction. This is
an executable acceptance coverage gap, not a claim that current runtime imports
Torch or opens sockets from contracts. Add scoped forbidden edges and negative
regressions for the maintained rules. Parent accepted this gap for correction.

## Checks and architecture assessment

The reviewer inspected application, transport, Triton, routing, scheduler, metrics,
plugin/composition, and architecture test assertions. In particular, the existing
tests cover binary outcome preservation, terminal model failures, reference queue
churn/expiry, immutable state, lease fencing, task supervision, and metadata alias
separation; their original assertions did not exercise the findings above.

Executed independently, without cache/bytecode writes or external services:

```text
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest -p no:cacheprovider -q \
  packages/triton-connector/tests/test_policy.py \
  packages/triton-connector/tests/test_adapters_triton.py \
  packages/triton-connector/tests/test_metrics.py \
  packages/triton-connector/tests/test_application.py
41 passed in 0.62s
```

The deterministic probes described above ran with `uv run --no-sync python -B`
using in-memory stubs and existing test ports. The initial broad quality result
and isolated Redis results supplied by the parent were not represented as
independent reviewer executions. No GPU result was available to this review.

Architectural placement is coherent: contracts expose values/protocols; policy
owns queue/routing state; application injects effects through ports; adapters own
Redis, Triton, HTTP, and file access; bootstrap owns client and plugin lifecycle.
The bounded scheduler uses eager heap removal rather than stale heap accumulation;
state snapshots preserve per-image routing and deep immutability. Runtime optional
SDK isolation is present in current source and packaging, subject to A1 enforcement.

The architecture record and progress ledger were still planning-state artifacts
at inspection: review pending, contract planned, no executed acceptance evidence
or complete diff reconciliation. Before acceptance, reconcile the entire new-file
scope including scripts, CI, examples, package configuration, docs, and checks;
record actual gate results and the fresh review of integrated fixes. Required GPU
profile or packaging gaps cannot be converted into passes by this runtime review.

## Fresh post-integration review — 2026-10-15

**Runtime and architecture implementation verdict: accepted.** The reviewer
reinspected the integrated fixes after the parent reported applicable verification,
reran the original failure probes independently, and found no unresolved runtime
correctness or architecture implementation findings in the reviewed scope. This
supersedes the initial changes-required verdict for R1–R6 and A1; it does not
declare the whole project or GPU/deployment acceptance complete.

Resolution evidence:

- **R1 resolved:** `recover` now holds its cursor locally and updates `_delivered`
  only when returning the completed batch. The original interrupted-second-row
  probe leaves the cursor and delivered set unchanged, then returns both rows on
  retry. The real Redis regression's failure injection and assertions were also
  inspected.
- **R2 resolved:** `_OWN_PENDING` atomically checks the current lease token,
  pending-entry existence and owner, then reads the payload. It distinguishes a
  missing pending payload from an entry already acknowledged. The independent
  concurrent-commit probe now returns only the still-pending row. Lua logic and
  the parent-executed real Redis concurrent-commit regression were inspected;
  reviewer probes used in-memory command semantics, not a Redis service.
- **R3 resolved:** `_until_stop` supervises both `transport.start` and the state/
  recovery initialization operation, cancels and joins startup tasks, and preserves
  heartbeat monitoring. Independent stalled-bootstrap and stalled-transport-start
  probes both returned within a 0.05-second test deadline after stop and closed
  both owned ports. These are correctness deadlines, not performance claims.
- **R4 resolved:** image-age conversion is inside the per-image failure boundary.
  A 400-digit timestamp through `DefaultEventAdapter` now produces one terminal
  error retaining the original raw fields and allows normal worker shutdown.
- **R5 resolved:** commit result zero is idempotent success only after Lua checks
  the current session; an actual ownership mismatch still raises OwnershipLost.
  An independent lost-success-response probe retried successfully with exactly
  one simulated publication. The real Redis regression asserts one output and
  zero pending entries after the injected lost response.
- **R6 resolved:** nonfinite Prometheus values are counted and skipped; malformed
  exposition becomes a handled PermanentError. Independent NaN/+Inf and parser
  failure probes emitted diagnostics and metrics without propagating failure.
- **A1 resolved:** runtime-wide export SDK rules now cover adapter/bootstrap as
  well as inner modules. Inner network/storage/process dependencies and concrete
  standard-library effect calls have executable checks, including aliased,
  transitive, type-only, and dynamic negative cases. All originally missed snippets
  are rejected. Positive tests preserve Path values, in-memory IO, injected port
  calls, and trusted bootstrap plugin loading. Arbitrary computed external plugin
  behavior remains the documented static-analysis limit.

The additional Triton metadata compatibility fix was reviewed: `_tensor_shape`
normalizes protobuf JSON integer strings and native integers at the adapter
boundary, rejects floats/booleans and dimensions below -1, and is used for encoded
input, standard decoder output, and explicit manifest shape validation. Batched
and unbatched string-dimension regressions execute through `infer`; actual response
shape/identity checks remain in place. This establishes unit-level compatibility
coverage, not the outcome of live GPU checks.

Fresh independent commands and results:

```text
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest -p no:cacheprovider -q \
  packages/triton-connector/tests/test_policy.py \
  packages/triton-connector/tests/test_adapters_triton.py \
  packages/triton-connector/tests/test_metrics.py \
  packages/triton-connector/tests/test_application.py \
  tests/architecture/test_boundaries.py
174 passed in 1.13s

uv run --no-sync python -B scripts/check_architecture.py
exit 0

PYTHONDONTWRITEBYTECODE=1 uv run --no-sync lint-imports --no-cache --no-logo
4 contracts kept; 0 broken
```

The independent deterministic probes used `uv run --no-sync python -B`, in-memory
Redis/test ports and `httpx.MockTransport`. They passed all seven finding checks;
no external network or services were started. The parent separately reported ten
passing real Redis integration tests, strict typing/lint verification, and its
broader runtime/architecture suite; those results remain parent evidence.

The current progress ledger correctly keeps final project acceptance pending.
The parent must still reconcile final architecture-record evidence and review,
finish the separate deployment/GPU/packaging gates, and run any checks affected by
later changes. No skipped or outstanding required gate is accepted by this review.

## Explicit JPEG input-shape follow-up — 2026-10-15

**Limited-scope verdict: accepted.** Reviewed the new optional `ModelSpec.input_shape`
contract, its validator, request reshaping and input-metadata comparison, the new
adapter regressions, and `examples/worker.yaml`. No runtime correctness or API
compatibility findings remain in this delta. No source or test files were edited.

Omitting `input_shape` preserves the original flat unbatched JPEG input and the
existing declared Triton batching behavior. An explicit `(1, -1)` with
`max_batch_size=0` reshapes the physical input to one row while leaving prediction
rank handling governed by `max_batch_size`; it does not strip a detection row or
classification dimension. Explicit shapes that describe multiple/ambiguous images
or disagree with declared Triton batching are rejected during manifest validation.
Shared contracts remain effect-free, and request allocation/metadata SDK handling
remain inside the adapter.

Independent in-memory probes confirmed:

- Omitted, explicit flat, and explicit singleton shapes preserve all JPEG bytes
  and the expected request shape.
- A singleton JPEG input preserves an unbatched three-class output vector.
- Eight incompatible/malformed metadata cases fail with PermanentError before
  inference: flat-versus-singleton mismatch, multiple rows, extra rank, boolean
  and float dimensions, nonnumeric dimensions, dimensions below -1, and absent
  shape metadata.
- Six invalid manifest combinations fail validation; explicit `(-1, -1)` remains
  valid with declared dynamic batching.
- Both models in the checked-in example load with `(1, -1)` and disabled Triton
  batching.

Executed independently:

```text
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest -p no:cacheprovider -q \
  packages/triton-connector/tests/test_adapters_triton.py \
  packages/triton-connector/tests/test_config.py \
  -k 'not yaml_load_and_environment_redis_override'
23 passed, 1 deselected in 0.32s
```

The one deselected configuration test writes a temporary YAML file; the reviewer
kept this pass read-only. The parent separately reported all 24 adapter/config
tests passing. Probe code ran with `uv run --no-sync python -B` and injected SDK
clients, without network or services. The existing batched/unbatched regression
tests and physical-byte/output assertions were inspected as well as executed.

At this checkpoint, `docs/deployment.md` still described only the earlier flat
unbatched shape. The parent confirmed that the deployment workstream owns and is
updating that documentation with the full `input_shape` contract. That documented
integration task and full live GPU/deployment verification remain separate from
this accepted runtime delta; they must be completed before project acceptance.
