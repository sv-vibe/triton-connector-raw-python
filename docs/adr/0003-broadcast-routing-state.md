# Replay routing state into each consumer before intake

Consumer groups divide images among workers, but a keyed routing update can affect any worker. Replay each retained side stream to its startup high-water mark, then follow new updates and evaluate each image against a versioned routing snapshot.

State for the image takes precedence over metadata routes and defaults. An explicit empty route skips work, and missing state can be required. Tombstones remove keys. Reaching the state cardinality limit stops processing to avoid silently forgetting a route. A restarted worker needs retained updates or a republished snapshot. [Routing precedence and state](../../packages/triton-connector/src/triton_connector/policy/routing.py) · [Startup and state reader](../../packages/triton-connector/src/triton_connector/application/worker.py) · [Policy tests](../../packages/triton-connector/tests/test_policy.py) · [Application tests](../../packages/triton-connector/tests/test_application.py)
