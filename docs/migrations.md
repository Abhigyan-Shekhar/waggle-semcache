# Schema migrations

The current schema version is stored in `schema_metadata`. On open, Waggle creates missing tables and indexes idempotently. Version 2 adds per-namespace/model index generations used to detect stale ANN sidecars; version 3 adds policy-invariant fingerprints; version 4 adds logical entry sizes, eviction metrics, and short-lived cross-process leases; version 5 adds optional persisted context/invariant JSON and a lookup audit table. Existing rows receive a conservative logical-size estimate during automatic migration. A database with a newer version is rejected rather than guessed at.

Future releases must add ordered, transactional migrations of the form `(from_version, to_version, function)`. A migration must:

1. acquire the normal write boundary;
2. run in one explicit transaction;
3. preserve `cache_entries` IDs and JSON values;
4. update `schema_metadata` only after all changes succeed; and
5. include upgrade, interrupted-upgrade, and newer-schema tests.

Embedding model changes are not schema migrations. Rows retain their original model ID and are skipped by an incompatible provider. Re-embedding should create/rebuild vectors explicitly; silently comparing incompatible spaces is forbidden.
