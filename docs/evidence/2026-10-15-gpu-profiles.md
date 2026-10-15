# Real Triton/DALI profile acceptance — 2026-10-15

Initial live checkpoint: both required server profiles passed the original corpus against their matching Python clients using task-owned GPU containers and isolated Redis fixtures. Final review subsequently found an exact-halfway rounding case outside that corpus; the corrected expanded suite and final acceptance are recorded below. The tracked test entry point is `tests/integration/test_triton_profiles.py`.

| Server image | Server/client version | Result | Elapsed |
| --- | --- | --- | --- |
| `nvcr.io/nvidia/tritonserver:25.03-py3` | `2.56.0` / `2.56.0` | 9 passed, 9 other-profile cases deselected | 82.69 s |
| `nvcr.io/nvidia/tritonserver:26.09-py3` | `2.73.0` / `2.73.0` | 9 passed, 9 other-profile cases deselected | 13.37 s |

Both commands exited zero. Recorded image identities and live server/model metadata are preserved in [25.03 metadata](2026-10-15-triton-2503.json) and [26.09 metadata](2026-10-15-triton-2609.json). The executable and Docker context were supplied through the fixture's environment variables; no shared service was commandeered.

## Executed scope

Each profile ran four square/odd/portrait/landscape cases through real GPU DALI and deterministic inference backends. JPEG bytes and filesystem loading produced identical predictions. End-to-end detection and raw-YOLO/NMS detection restored original-pixel coordinates; classification returned all three classes. Responses reported exact model version `1`, and gRPC statistics contained positive inference counts.

Four further cases compared every preprocessing pixel against the native CPU reference using deterministic nonuniform grayscale JPEGs. Detection tensors had shape `[1,3,640,640]`; classification tensors had shape `[1,3,224,224]`. Absolute tolerances were one uint8 intensity step after normalization: `1/255 + 1e-6` for detection and `1/(255*0.224) + 1e-6` for classification, with relative tolerance zero. Scale/padding values and each profile's geometry wire rank were checked separately.

The ninth case ran real Redis through `run_application`, side-stream routing, two selected Triton models, combined MessagePack outcomes, atomic acknowledgments and metrics publication. Both bytes/path input events preserved every original binary field, returned all predictions, and left zero pending group entries. Metrics had exactly `component`, `measure`, `ts`, `value`, including completed-image count, Triton inference count and Prometheus request-success measurements.

## Failures reproduced and corrected

- Protobuf JSON tensor dimensions arrived as decimal strings. The adapter now validates and normalizes them before comparing contracts.
- Rank-one JPEG input caused a 26.09 server SIGFPE. Minimal echo/decode probes isolated the physical tensor contract: explicit `[1,N]` input works with Triton batching disabled. Generated manifests now declare this shape, and DALI returns per-sample CHW without duplicating its batch axis.
- The 25.03 decoder's default CPU affinity failed with an NVML capability error. Configurable decoder affinity now defaults to false.
- Dynamic DALI resize arguments require float tensors. Explicit floor operations also correct padding, classification resize dimensions and crop centers; disabling resize antialiasing matches the native reference. Patterned-image probes reproduced large discrepancies before these corrections and bounded them to one pixel afterward.
- Geometry output differs between profiles: `[1]` on 25.03 and `[1,1]` on 26.09. Generated preprocessing/rescale configurations agree within each profile; public prediction formats remain identical.

An isolated 25.03 cold full-graph request took 63.6007 s before succeeding. Minimal echo/JPEG decoding was fast, so this observation is recorded as graph initialization time rather than attributed to decoding or asserted to be CUDA compilation. Integration fixtures explicitly allow 120 s for inference; production retains its configurable 30 s default. Warm-up or an appropriate explicit timeout is an operational choice.

These tests validate serving, preprocessing and transport contracts with deterministic fixture inference. They do not establish accuracy or export parity for arbitrary pretrained checkpoints, FP16 models, or optional visualization SDKs. Containers were removed by fixture teardown; final ownership cleanup is recorded in the main verification record.

## Precision follow-up observations

The expanded halfway corpus reproduced T6 on the real pre-fix 26.09 pipeline: height 909, width 2304 yielded resized height 253/padding 193 instead of 252/194. The first FLOAT64 revision then failed on both profiles because classification `fn.reductions.min` rejects DOUBLE input. That intermediate revision is not accepted. The two-value minimum is being changed to the elementwise arithmetic operator; both expanded profile suites must pass afterward.

## Final expanded acceptance

The final implementation uses FLOAT64 shape/scale arithmetic and the supported elementwise `dmath.min` for classification. Both matching-client expanded suites exited zero:

| Profile | Result | Elapsed | Final metadata and generated repository hashes |
| --- | --- | --- | --- |
| 25.03 / client 2.56.0 | **13 passed**, 13 other-profile cases deselected | 83.35 s | [25.03 final provenance](2026-10-15-triton-2503-final.json) |
| 26.09 / client 2.73.0 | **13 passed**, 13 other-profile cases deselected | 13.84 s | [26.09 final provenance](2026-10-15-triton-2609-final.json) |

Each profile now includes 909×2304 and 2304×909 in both whole-pixel/geometry parity and end-to-end prediction cases, in addition to the original four shapes. The same one-intensity-level tolerance applies. All **26 required live tests passed**; each provenance file records SHA-256 values for the 29 generated model repository files. Initial successful checkpoints, the real pre-fix failure and the intermediate unsupported-operator failure remain distinct above.

Commands used each profile's Python environment and the fixture's configured Docker/Redis executables:

```bash
RUN_TRITON_GPU=1 <matching-python> -m pytest tests/integration/test_triton_profiles.py -m gpu -k 25.03 --basetemp=<isolated-evidence-directory> -q -x
RUN_TRITON_GPU=1 <matching-python> -m pytest tests/integration/test_triton_profiles.py -m gpu -k 26.09 --basetemp=<isolated-evidence-directory> -q -x
```

Both containers were healthy before teardown, with `OOMKilled=false` and no state error. A final label-filtered Docker listing found no task containers; process inspection found no owned test/probe/Redis processes. Images remain in the normal Docker cache. Final code/architecture review is [accepted](2026-10-15-tools-review.md); it is separate from the executed live results recorded here.
