# Health Data Pipeline

## Project Overview

This take-home project is a local health data platform built with Python,
DuckDB, Pandas, PyArrow, and Parquet. It ingests wearable CSV data into an
immutable Bronze layer, transforms valid measurements into a FHIR-inspired
Silver representation, stores current consent state, and performs
consent-checked reads with an access audit.

The project is intentionally local and assessment-sized. It does not claim
full FHIR compliance, anonymity, regulatory compliance, or production-grade
security.

## Architecture

The implementation uses a Bronze-to-Silver medallion design:

- **Bronze:** raw source values plus technical lineage metadata in immutable
  Parquet files.
- **Silver:** validated, normalized, pseudonymous Observation rows in DuckDB.
- **Control data:** ingestion and transformation state, current consent, quality
  rejections, and access-audit events in DuckDB.

There is no Gold layer, API, UI, cloud deployment, or streaming component.

## Data Flow

1. Initialize the DuckDB schema.
2. Hash and ingest a wearable CSV into Bronze Parquet.
3. Transform a completed Bronze batch into Silver observations and quality
   rejections.
4. Normalize and load current consent state from CSV.
5. Authorize each read against consent before querying Silver.
6. Commit exactly one audit event for every normal allowed or denied read.

## Directory Structure

```text
.
|-- data/
|   |-- input/       # committed synthetic CSV examples
|   |-- bronze/      # generated immutable Parquet
|   `-- database/    # generated DuckDB database
|-- src/health_platform/
|   |-- config.py
|   |-- database.py
|   |-- ingest.py
|   |-- transform.py
|   |-- quality.py
|   |-- normalization.py
|   |-- identity.py
|   |-- consent.py
|   |-- audit.py
|   `-- models.py
|-- tests/
|-- README.md
|-- DESIGN.md
`-- pyproject.toml
```

Generated data, DuckDB files, Parquet files, logs, caches, virtual
environments, and `.env` are excluded by `.gitignore`.

## Requirements

- Python 3.11 or newer
- A local filesystem that supports hard links for atomic Bronze publication
- No external database or service

Runtime dependencies are DuckDB, Pandas, and PyArrow. Pytest is the only
development dependency.

## Installation

From the repository root, create and activate a virtual environment, then
install the package and test dependency:

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
```

Activation is shell-specific. For example, PowerShell uses
`.\.venv\Scripts\Activate.ps1`; POSIX shells use `source .venv/bin/activate`.

## Configuration

The Python interfaces accept explicit paths and secrets, which is recommended
for tests and isolated runs. When arguments are omitted, these environment
variables are used:

| Variable | Behavior |
|---|---|
| `HEALTH_PLATFORM_DB_PATH` | Optional DuckDB path; defaults to `data/database/health_platform.duckdb`. Relative values resolve from the repository root. |
| `PSEUDONYMIZATION_SECRET` | Required for an allowed read when no explicit secret is passed. |

`.env.example` is a reference only: the application does not automatically
load a `.env` file. Set variables in the process environment or pass values to
the Python functions. Never commit a real secret.

Naive source timestamps are currently interpreted in the fixed
`Asia/Ho_Chi_Minh` timezone; there is no environment override.

## Synthetic Sample Data

Two committed synthetic inputs are available:

- `data/input/wearable.csv`: 20 rows, including valid measurements, a missing
  heart rate, heart rate `999`, an invalid timestamp, negative sleep minutes,
  a missing member, and an exact duplicate.
- `data/input/consent.csv`: 10 rows, including active and inactive consent,
  mixed case and whitespace, invalid rows, and a duplicate
  `MEMBER-001 + care` key whose later `inactive` row wins.

The consent identities align with the wearable sample. `MEMBER-004` therefore
demonstrates an allowed read with observations, while `MEMBER-001` demonstrates
later-row-wins inactive consent.

## Database Initialization

Run this Python code from the repository root:

```python
from health_platform.database import initialize_database

initialize_database()
```

Initialization is idempotent and creates `ingestion_files`, `consents`,
`silver_observations`, `quality_rejections`, `transformation_runs`, and
`access_audit`.

## Bronze Ingestion

The wearable CSV must include `user_id`, `timestamp`, `heart_rate`, and
`sleep_minutes`. Extra source columns are retained, but reserved Bronze metadata
column names are rejected.

```python
from health_platform.ingest import ingest_wearable_csv

ingestion = ingest_wearable_csv("data/input/wearable.csv")
print(ingestion.status, ingestion.row_count, ingestion.file_hash)
```

For the bundled sample, a fresh run returns `completed` with 20 rows. Repeating
the same content returns `skipped`. Bronze preserves invalid and duplicate
source values; validation belongs to the Silver transformation.

## Silver Transformation

Transform all completed, not-yet-completed Bronze batches with an explicit
local secret:

```python
from health_platform.transform import transform_completed_bronze

results = transform_completed_bronze(
    secret="replace-with-a-long-random-secret",
)
for result in results:
    print(result.status, result.observation_count, result.rejection_count)
```

Alternatively, call `transform_bronze_batch(file_hash, secret)` for one hash.
On a fresh database, the bundled wearable sample produces 31 Silver
observations and 6 quality rejections. A completed batch is skipped on rerun.
Silver is a relational, FHIR-inspired projection rather than serialized FHIR
resources.

## Consent Loading

Consent CSV input must contain exactly `member_id`, `purpose`, and `status`.
Supported purposes are `care` and `research`; supported statuses are `active`
and `inactive`. `revoked` is rejected.

```python
from health_platform.consent import load_consents

consent = load_consents("data/input/consent.csv")
print(
    consent.status,
    consent.inserted_count,
    consent.updated_count,
    consent.rejected_count,
)
```

The bundled sample returns `completed_with_rejections`, inserts 6 current-state
records on a fresh database, and counts 3 invalid rows. An identical reload
inserts and updates nothing. Member IDs are trimmed and uppercased; purpose and
status are trimmed and lowercased. Within one file, the later duplicate
member-purpose row wins.

## Consent-Checked Reads

Only active `care` consent permits a read. Consent is evaluated before any
Silver query. An active member with no matching observations is allowed and
returns an empty list; denials also return no observations but use a denial
reason code.

```python
from health_platform.consent import read_member_observations

result = read_member_observations(
    "MEMBER-004",
    purpose="care",
    pseudonymization_secret="replace-with-a-long-random-secret",
)
print(result.decision, result.reason_code, result.observation_count)
```

After loading and transforming the bundled samples, this prints
`allowed CONSENT_ACTIVE 2`. Returned Observation dictionaries exclude raw
member IDs and internal lineage fields.

## Audit Behavior

Every normal call to `read_member_observations` commits exactly one
`access_audit` row, whether the decision is allowed or denied. Allowed reads
record the returned count; denied reads record zero. Repeated identical reads
create separate UUID-based events because access events are intentionally
append-only and non-idempotent.

The read result is not returned if its audit insert fails. Audit data contains
the normalized requested member ID, pseudonymous member key when available,
purpose, decision, reason code, count, and request time. It does not contain
health values or Observation payloads. The local audit table is not
tamper-resistant storage.

## Running Tests

Run the complete suite:

```bash
pytest -v
```

Run focused suites when developing one layer:

```bash
pytest tests/test_database.py -v
pytest tests/test_ingest.py -v
pytest tests/test_transform.py -v
pytest tests/test_quality.py -v
pytest tests/test_consent.py -v
pytest tests/test_read_service.py -v
pytest tests/test_audit.py -v
pytest tests/test_privacy.py -v
```

## Current Limitations

- Local single-process design with no concurrency coordination.
- Current-state consent only; no consent history or revocation status.
- Only `care` reads are authorized; research consent is stored but not used for
  reads.
- One Observation per member, local day, and observation type.
- Fixed timezone for naive timestamps.
- No automatic `.env` loading or command-line interface.
- No encryption, external authentication, authorization service, retention
  enforcement, tamper-resistant audit, API, UI, streaming, cloud deployment,
  or Gold layer.

## Future Production Improvements

A production implementation would need managed secrets, encryption at rest and
in transit, authenticated caller identity, richer policy enforcement, consent
history, retention and deletion controls, restricted tamper-resistant audit
storage, concurrency controls, operational reconciliation, observability,
schema evolution, and deployment-specific backup and recovery. Regulatory and
FHIR conformance would require separate, formal validation; neither is claimed
here.
