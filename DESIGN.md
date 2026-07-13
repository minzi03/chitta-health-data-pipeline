# Design Note

## Architecture

The project uses a local Bronze-to-Silver medallion pipeline. DuckDB was chosen
because it is embedded, open source, transactional, and easy to inspect without
running a database service. Bronze is stored as Parquet; Silver observations and
control tables are stored in DuckDB. There is deliberately no Gold layer,
streaming, API, cloud deployment, or infrastructure code.

Bronze is immutable so the received source can be replayed and audited. A CSV is
hashed incrementally with SHA-256; `ingestion_files.file_hash` is the idempotency
key. Completed content is skipped, changed content creates a new batch, and a
failed hash remains retryable. Bronze preserves every source value and adds
`_source_file`, `_source_file_path`, `_source_file_hash`,
`_ingestion_batch_id`, `_ingested_at`, and `_source_row_number`. Parquet is
written through a temporary file and published without replacing an existing
artifact.

## Silver and Data Quality

One valid wearable row can produce two relational, FHIR-inspired Observations:

| Type | LOINC | UCUM |
|---|---|---|
| Heart rate | `8867-4` | `/min` |
| Sleep duration | `93832-4` | `min` |

This is not a complete FHIR resource or a conformance claim. Required identity
and timestamp failures reject the whole source row. Metrics are independent:
invalid heart rate does not discard valid sleep, and invalid sleep does not
discard valid heart rate. Heart rate must be 30–220; sleep must be 0–1440
minutes. Missing, non-numeric, out-of-range, source-duplicate, and
observation-duplicate cases receive stable rule codes in `quality_rejections`.

Timezone-aware timestamps retain their source-local date and are converted to
UTC. Naive timestamps use `Asia/Ho_Chi_Minh`; `effective_date` is calculated
before UTC conversion. Member IDs are trimmed, uppercased, and pseudonymized
with HMAC-SHA256 using an external secret.

Exact source duplicates exclude Bronze metadata from the comparison and retain
the earliest source row. Silver enforces one Observation per
`member_key + effective_date + observation_type`; earliest event time wins,
with source row and hash as tie-breakers. Observation and rejection IDs are
SHA-256-derived from source lineage and rule/type, never processing time.
Observations, rejections, and transformation completion commit in one DuckDB
transaction; failure rolls them back and leaves the batch retryable.

## Consent, Read, and Audit

`consents` stores normalized current state keyed by `member_id + purpose`.
Supported purposes are `care` and `research`; statuses are `active` and
`inactive`. Invalid rows are counted without storing their raw contents. For
duplicates within one CSV, the later valid row wins. Identical reloads are
no-ops; changed status is updated transactionally.

Reads are consent-first. Only active `care` consent is allowed. A denial returns
no observations and never queries Silver. An allowed read derives the same HMAC
member key used by transformation and returns only the safe Silver projection.
Every allowed, denied, or allowed-with-no-data invocation commits exactly one
`access_audit` event before returning. Audit events use UUIDs and are
intentionally non-idempotent.

## Privacy and Trade-offs

Raw member identity is confined to Bronze, consent, and access audit. Silver,
quality rejections, deterministic IDs, normal read results, and diagnostic
messages exclude raw member IDs. Secrets are not stored in files, DuckDB, audit,
or result models. HMAC is pseudonymization, not encryption or anonymity.

The local filesystem and DuckDB cannot form one atomic transaction, so a crash
between Parquet publication and metadata completion can leave an orphan for
later reconciliation. Other accepted limitations are single-process operation,
current-state-only consent, one observation per member/day/type, a mutable local
audit table, and no authentication, encryption, retention enforcement, or
regulatory-compliance claim.
