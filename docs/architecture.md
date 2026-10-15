# Module architecture

The workspace separates serving from optional model preparation. Shared contracts contain values and structural ports. Policy owns scheduling, immutable routing state and bounded metric aggregation. Application orchestrates these decisions through injected ports. Adapters own Redis, Triton gRPC, file access and observability effects. Bootstrap validates configuration, loads trusted extensions, owns client lifecycle and supervises shutdown.

```mermaid
flowchart TD
    bootstrap --> adapters
    bootstrap --> application
    adapters --> policy
    application --> policy
    policy --> contracts
    adapters --> contracts
    tools[Deployment tools] --> contracts
    tools --> public[Public outcome API for optional pipeline tests]
```

Runtime never imports deployment tooling, typed_flow, Torch or model-export code. Heavy tools are optional extras. Deployment stream testing uses only the public outcome API. Third-party untyped SDKs are narrowed at adapters; inner signatures expose project protocols, not SDK objects. The application uses Pydantic for configuration and Loguru diagnostics; these are explicit dependencies rather than network/storage effects.

`import-linter` enforces inward layers and infrastructure separation. The AST checker covers type-only imports, literal dynamic imports, aliased loaders, relative imports and transitive forbidden dependencies, with negative regression cases. Arbitrary runtime-computed plugin imports cannot be statically proven; configured factories are trusted bootstrap effects. Source scanning also prohibits future annotations and direct filesystem effects in inner modules.

The implementation decisions, affected paths, review and check evidence are indexed by [the architecture record](plans/bootstrap/architecture.json). The [progress ledger](plans/bootstrap/progress.md) remains authoritative for acceptance status.
