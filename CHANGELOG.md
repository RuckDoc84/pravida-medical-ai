# Changelog

## v0.2.0-rc.1 — draft; not published

- Preserve the four public alias translations, authenticated discovery and nonstreaming completion response shape.
- Replace shared plaintext credential files with scoped, expiring, revocable and rotatable digest-only credentials.
- Enforce exact CPU chat-template counts and reserve all quotas transactionally before forwarding.
- Reconcile actual counts and cache state; persist ambiguous submissions and require offline operator recovery.
- Bound request bodies, upstream response bytes and deadlines; reject unsupported framing and request fields.
- Test with a disposable real HTTP backend and a separate serial full-model acceptance suite.

External proxy acceptance, remote staging, independent security review and publication are separate gates.
