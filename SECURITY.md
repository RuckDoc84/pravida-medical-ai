# Security and recovery

**Exposure:** Loopback only. Do not configure a reverse proxy, public tunnel or external route until its exact deployment has passed separate acceptance and the project owner has approved it. Do not treat a successful benchmark as a security certification. No HIPAA compliance is claimed.

## Report a concern

Send a private report to the project owner via the authenticated Pravida collaboration channel. Do not file a public issue containing a token, patient data, a live address, or sensitive reproduction details. Until a private repository/security-advisory intake is verified, no public inbox is advertised.

## Local operations

`manage_gateway_credentials.py --db PATH` supports `init`, `issue`, `rotate ID`, `revoke ID`, `list`, `status`, and `clear REQUEST_ID --confirmed-backend-idle`. Issuance/rotation require an interactive TTY; never use a recorded terminal or paste the bearer into a shell argument, a log, or a ticket. `list` shows quotas, expiration and revocation only. Keep the owner-only state directory (`0700`), SQLite DB and lock (`0600`) on the Mac's internal filesystem. Use a non-replaceable path from trusted ancestors; the gateway rejects symlinks, untrusted writable ancestors and granting macOS ACL entries on the state path. Never replace a lost or damaged DB with a fresh one while inference might still be running. Credential expiry uses the machine's wall clock.

Each accepted request transactionally debits its complete allocation and writes a durable active audit row before contacting the engine. SQLite uses the DELETE journal with `synchronous=EXTRA`, and requests full filesystem sync on macOS. These settings are verified per connection; no power-loss experiment was performed. Clean completions additionally require the exact reported backend model identity and record actual usage separately; interrupted, timed-out, invalid and completed requests all retain their original debit. The gateway intentionally continues an accepted request after a downstream disconnect so it can reconcile it if possible. A crash or failed reconciliation leaves evidence in SQLite. On startup, an existing active row becomes uncertain. A process-local fault also disables further admissions when state I/O fails. Audit records contain identifiers, a fixed profile, timestamps, allocated and actual counts, and a state — no authorization, content, raw reasoning or network metadata. Finalized records older than 30 days are pruned during successful admission; unresolved records are never pruned automatically. SQLite is capped at 64 MiB for the main DB; rollback journaling needs additional disk headroom. Do not turn off durability or delete records to get past disk errors. Expired credentials and cumulative quota counters are not automatically purged. Rotate/archive the entire system appropriately before the cap is reached.

## If health reports `review_required`

1. Prevent new clients from submitting; stop only the gateway and confirm that every gateway process using the ledger is down. Do not stop or restart the backend without operator authorization.
2. Use `status` to identify unresolved request IDs. Inspect trusted backend-side completion/queue evidence, socket state and the operator's incident timeline. `GET /health` alone is not proof that the backend is idle. If there is no reliable evidence, leave the latch set.
3. When the operator has independently confirmed idle, run `clear REQUEST_ID --confirmed-backend-idle` for each investigated request while the gateway is offline. The exclusive runtime lock prevents clearing while a gateway process owns the ledger. The command records the new state and keeps all quota debits.
4. Restart only the gateway and recheck authorized `/health`; investigate a remaining fault before admitting clients. Do not restore an older DB over a live ledger; restoration can roll back allocation history and latch state.
