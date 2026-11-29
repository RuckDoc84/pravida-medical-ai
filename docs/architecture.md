# Architecture

Authorized loopback client → Uvicorn/h11 → Starlette gateway → trusted MLX backend. JSON validation and the isolated, offline tokenizer precede SQLite reservation. Committed metadata governs admission and reconciliation, and only a new allow-listed response object is emitted. The operator, not the HTTP API, manages credentials and clears an investigated latch. The original v0.3 engine and reasoning controller are not modified by the gateway.

See [the threat model](../THREAT_MODEL.md) and [the replay plan](reproducibility.md). No remote route or gateway-to-engine network bridge is configured by this repository.
