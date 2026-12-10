# Redis–Triton decisions

These decisions describe `main` at `316515949cb3c5036bc1377332fa6e5ee9c13bd9`. These records supersede the decision list in the [previous DOCS.md](https://github.com/sv-vibe/triton-connector-raw-python/blob/316515949cb3c5036bc1377332fa6e5ee9c13bd9/DOCS.md#decisions). The reference retains the exact stream formats, supported profiles, configuration switches and calibration thresholds. Earlier implementation plans and migration guidance are identified in its [history](../../DOCS.md#history).

- [0001 · Keep model build dependencies outside the serving worker](0001-isolate-worker-and-deploy-tools.md)
- [0002 · Fence outcome publication with the consumer lease](0002-fence-outcome-publication.md)
- [0003 · Replay routing state into each consumer before intake](0003-broadcast-routing-state.md)
- [0004 · Bound metrics independently of outcome delivery](0004-bound-telemetry.md)
- [0005 · Give workers a single-image JPEG ensemble contract](0005-serve-encoded-single-images.md)
- [0006 · Correlate model comparisons and performance results with their inputs](0006-correlate-evaluation-and-performance.md)

[Current verification plan](../current-plan.md)
