# memory-vault

**A personal AI knowledge management system — capture everything, forget nothing, ask it anything.**

> Status: 🚧 in active development. The ingestion pipeline is built and tested; the semantic-search / RAG layer is next.

I save a lot of things — Telegram messages, PDFs, articles — and then can never find them again. memory-vault is my answer: a private "second brain" backend that captures content from the places I already use, extracts and normalises it into structured knowledge items, and will let me search and ask questions over everything I have saved, with sources.

The design goal is not a demo. It is a small system built to production standards — idempotent processing, transactional outbox, bounded streaming, strict typing and a large test suite — because a personal memory you cannot trust is worse than none.

## How it works

```mermaid
flowchart LR
    TG[Telegram bot<br/>messages & PDFs] --> IN[Ingestion]
    WEB[Web pages<br/>URLs in messages] --> IN
    IN --> OUT[(Transactional outbox<br/>PostgreSQL)]
    OUT --> W[Async workers]
    W --> EX[Extraction & normalisation<br/>PDF text · web content · plain text]
    EX --> KI[(Knowledge items<br/>PostgreSQL + pgvector)]
    W --> S3[(Source files<br/>S3-compatible storage)]
    KI -.-> AI[Embeddings · semantic search · RAG Q&A<br/><i>in development</i>]
    API[FastAPI] --> KI
```

1. **Capture** — forward a message or PDF to the Telegram bot, or send it a link.
2. **Store reliably** — the raw source is persisted first (PostgreSQL + S3-compatible object storage); nothing is processed inline in the request path.
3. **Process asynchronously** — outbox workers extract text (PDF, web pages, plain text), normalise it and create structured knowledge items, with retries, leases and idempotency so replays are safe.
4. **Retrieve** *(in development)* — embeddings in pgvector, semantic search and RAG-style question answering over your own saved content, with citations back to the source.

## What's implemented

- ✅ Telegram ingestion (aiogram): text messages, PDF documents, URLs
- ✅ Content extraction: PDF text, web-page fetching/extraction with SSRF-aware transport, plain-text normalisation
- ✅ Structured knowledge items in PostgreSQL (SQLAlchemy async + asyncpg, Alembic migrations), pgvector-ready database image
- ✅ Transactional outbox with async workers: retries, leases/heartbeats, idempotent handlers, dead-letter states
- ✅ Private source-file storage in an S3-compatible object store, with bounded streaming downloads, backpressure and orphan/stale-file reconciliation
- ✅ Content chunking pipeline: recursive boundary-preserving chunks, versioned specs, PDF page ranges and rebuild-safe atomic persistence
- ✅ FastAPI service layer
- ✅ Engineering discipline: Python 3.15, strict mypy, ruff, 1,300+ pytest tests

## Roadmap

- 🔜 Embeddings pipeline (pgvector)
- 🔜 Semantic search over saved knowledge
- 🔜 RAG question answering with source citations (LLM API)
- 🔜 Audio transcription as another capture source
- 🔜 Web UI for browsing and asking

## Tech stack

| Area | Choices |
| --- | --- |
| Language | Python 3.15, fully async, strict typing |
| API / bot | FastAPI, aiogram (Telegram) |
| Data | PostgreSQL 17 + pgvector, SQLAlchemy 2 (async), asyncpg, Alembic |
| Storage | S3-compatible object storage (Silo/MinIO locally) |
| Processing | Transactional outbox + custom async workers |
| Extraction | pypdf, lxml, httpx/aiohttp |
| Tooling | uv, pytest, ruff, mypy (strict), Docker Compose |

## Architecture highlights

- **No work in the request path.** Capture only persists; all extraction and processing happens in outbox workers, so a slow PDF or a dead website never blocks the bot.
- **Idempotent by design.** Unique constraints on `(user, source type, source id)`, replay-safe handlers and explicit `PENDING / PROCESSING / PROCESSED / FAILED` states everywhere.
- **Bounded resources.** Streaming downloads with a bounded queue and per-write deadlines; hard limits on file size, presigned-URL lifetime and extraction time.
- **Failure is a first-class state.** Retryable vs terminal error codes, reconciliation passes for orphaned files, and cleanup tooling with meaningful exit codes.

## Getting started

```bash
# 1. Infrastructure: PostgreSQL (pgvector), Redis, S3-compatible storage
docker compose up -d postgres minio

# 2. Configure environment
cp .env.example .env   # set TELEGRAM_BOT_TOKEN and storage credentials

# 3. Install and migrate
uv sync
uv run alembic upgrade head

# 4. Run
uv run uvicorn memory_vault.main:app --reload

# Tests (default suite needs only PostgreSQL)
uv run pytest
```

## Implementation notes

## Content chunking

Chunking is an additive pipeline over `SUCCESS` `content_extractions`; it never
mutates `KnowledgeItem` (`content`/`content_hash`/`status`) or
`content_extractions` rows. Tables:

- `content_chunk_sets`: one row per `(content_extraction_id, config_hash)` with
  strategy/tokenizer identity, chunk/token totals, source content hash, source
  title/metadata snapshot and timestamps.
- `content_chunks`: ordered chunks with exact 0-based half-open `[start_char,
  end_char)` offsets into the stored extraction content, content hash, token
  count, page range, heading path JSON and per-chunk metadata (PDF
  `page_numbers`).

Defaults: strategy `recursive` version `1`, tokenizer `whitespace` version `1`,
`target_tokens=400`, `max_tokens=600`, `overlap_tokens=50`. Headings are ATX
lines (`#`..`######`) at column 0 and are preserved at chunk boundaries;
paragraph and line boundaries are preserved recursively; page spans come from
PDF extraction metadata (`metadata["pages"]`). Configuration identity is
SHA-256 over the canonical JSON of all seven strategy/tokenizer/config fields.

Events:

- `chunking.requested` (aggregate `content_extraction`, emitted atomically with
  a new `SUCCESS` extraction; also enqueued by the rebuild CLI).
- `content.chunked` (aggregate `content_chunk_set`, emitted atomically with the
  chunk set and chunks); an ack handler processes it without DB access.
- The active chunk set for an extraction is ordered by `strategy_version DESC,
  created_at DESC, id DESC`; rebuilding with a new config/version writes a new
  set without exposing partially generated sets.

Rebuild/backfill missing chunk sets without object storage or extra env vars:

```bash
uv run python -m memory_vault.services.chunking_rebuild \
  [--strategy-name recursive] [--strategy-version 1] [--batch-size 100]
```

Exit codes: `0` success, `1` database/enqueue failure, `2` unknown
strategy/config. `scanned` counts candidates returned by discovery after
filtering out `EMPTY`/`FAILED`/already-built extractions (and includes
per-candidate rechecks such as a concurrently-created set or pending
`chunking.requested` event). Released specs and tokenizers must never be
removed: they stay registered forever so in-flight events referencing them
remain processable. No new environment variables are required for chunking.

## Source file storage

Source files (currently Telegram PDF documents) are stored privately in an
S3-compatible object store. `docker-compose.yml` runs Silo
(`pgsty/silo`) on `localhost:9000` (console on `localhost:9001`) with the
`minio_data` volume:

```bash
docker compose up -d postgres minio
```

Configure the application through environment variables (see `.env.example`):

| Variable | Default | Notes |
| --- | --- | --- |
| `STORAGE_ENDPOINT_URL` | `http://localhost:9000` | S3-compatible endpoint |
| `STORAGE_BUCKET` | `memory-vault` | private bucket, auto-created at worker startup |
| `STORAGE_REGION` | `us-east-1` | signing region |
| `STORAGE_ACCESS_KEY` | required | must match `MINIO_ROOT_USER` |
| `STORAGE_SECRET_KEY` | required | must match `MINIO_ROOT_PASSWORD` |
| `STORAGE_USE_PATH_STYLE` | `true` | path-style addressing for local stores |
| `STORAGE_CONNECT_TIMEOUT_SECONDS` | `5.0` | |
| `STORAGE_READ_TIMEOUT_SECONDS` | `30.0` | |
| `STORAGE_MAX_ATTEMPTS` | `3` | S3 client attempts |
| `STORAGE_MAX_OBJECT_BYTES` | `20971520` (20 MiB) | hard upper bound |
| `STORAGE_PRESIGN_TTL_SECONDS` | `300` | maximum presigned GET lifetime |
| `STORAGE_ENSURE_BUCKET` | `true` | `head_bucket`/`create_bucket` at startup |
| `STORAGE_TEMP_DIR` | unset | optional temp directory for downloads (validated/created when the outbox worker starts) |
| `TELEGRAM_DOWNLOAD_TIMEOUT_SECONDS` | `60` | total per-document Telegram download timeout (1–600 s) |

The default test suite uses an in-memory fake and requires only Postgres (no
network, Silo or Telegram). To run the gated real-Silo test:

```bash
SILO_TEST_ENDPOINT=http://localhost:9000 \
SILO_TEST_BUCKET=memory-vault-test \
SILO_TEST_ACCESS_KEY=... \
SILO_TEST_SECRET_KEY=... \
uv run pytest -m silo tests/storage/test_s3_silo_integration.py
```

### Source-file storage reliability notes

- **Bounded streaming buffers:** Telegram downloads stream through a writer
  thread with a 4-chunk bounded queue (incremental temp-file writes, no
  whole-file memory buffering). Backpressure is bounded by a 3 s total
  per-write deadline (well under the default 20 s outbox lease heartbeat); a
  stalled writer raises the retryable code `SOURCE_FILE_BACKPRESSURE`, the
  `SourceFile` stays `PENDING`, and the outbox retries. A bounded event-loop
  stall (at most the deadline) is accepted to keep aiogram's public
  `download_file(destination=...)` API.
- **Bounded writer shutdown:** `finish()`/`abort()` drain and join this writer
  off the event loop with a 3 s timeout. If the writer thread is still alive at
  timeout, the handler logs a warning and leaves the in-use temp file and its
  open descriptor (`source-*.part` or `extract-*.pdf`, in `STORAGE_TEMP_DIR`
  when configured) for operator cleanup instead of closing/unlinking under an
  active write. The coroutine returns/propagates promptly. Retryable code in
  this case: `SOURCE_FILE_WRITER_TIMEOUT`.
- **Other documented retryable/terminal codes:** `SOURCE_FILE_MEMORY`
  (out-of-memory while storing, retryable), `TEMP_FILE_WRITE_TIMEOUT`
  (extraction temp write stalled, retryable, temp file left for operator
  cleanup), and `PDF_IO_ERROR` (stored temp PDF read failure during extraction,
  retryable).

Orphan/stale source files are reconciled with:

```bash
uv run python -m memory_vault.storage.cleanup
```

Cleanup Pass A abandons stale `PENDING` rows only when their
`source_file.received` outbox event is `FAILED` or missing (and no
`PENDING`/`PROCESSING` event exists), locking the row and re-checking event
state before marking `FAILED` (`PROCESSING_ABANDONED`) and deleting the object.
Pass B only deletes objects whose key has no `SourceFile` row or whose row is
`FAILED`; `PENDING` and `STORED` objects are never deleted by Pass B (a
concurrent finalize is serialized with a row lock). Malformed keys under the
prefix are skipped, logged and counted. The CLI does not create/ensure the
bucket: a missing or forbidden bucket is reported as a storage/configuration
error. Exit codes are `0` success, `1` delete failures, `2` storage or
configuration error.
