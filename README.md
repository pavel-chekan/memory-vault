# memory-vault

**A personal AI knowledge management system — capture everything, forget nothing, ask it anything.**

> Status: 🚧 in active development. Ingestion, extraction, chunking and embeddings are built and tested; retrieval APIs and RAG are next.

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
- ✅ Embeddings pipeline: provider-independent batching, pgvector exact cosine search, local Qwen3-Embedding-0.6B via OpenAI-compatible HTTP, rebuild/backfill CLI
- ✅ FastAPI service layer
- ✅ Engineering discipline: Python 3.15, strict mypy, ruff, 1,500+ pytest tests

## Roadmap

- 🔜 ANN indexes and search APIs over the embeddings pipeline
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
# Or use `make up` to start all compose services plus the local llama-server.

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


## Embeddings

Embedding generation is an additive pipeline over `content_chunk_sets`. It never
mutates chunk sets or chunks. Tables:

- `chunk_embedding_sets`: one row per `(chunk_set_id, spec_hash)` storing the
  provider, canonical model (`base@revision#quantization`), dimensions,
  `spec_hash`, timestamps and nullable `completed_at`. Unique on
  `(chunk_set_id, spec_hash)`; partial index on `spec_hash` where
  `completed_at IS NOT NULL`.
- `chunk_embeddings`: one vector row per `(embedding_set_id, chunk_id)` with
  pgvector `vector` column, dimensions, `chunk_content_hash` snapshot and
  timestamps; `UNIQUE (embedding_set_id, chunk_id)` and
  `CHECK (vector_dims(embedding) = dimensions)`.

The Alembic migration `e6f7a8b9c0d1` runs `CREATE EXTENSION IF NOT EXISTS vector`.
Upgrading requires the pgvector extension to be installable in PostgreSQL; the
downgrade deliberately drops only the embedding tables and keeps the shared
`vector` extension.

### Identity, models and instructions

`EmbeddingSpec` identity is `(provider, canonical_model, dimensions)` where
`canonical_model` is `model@revision#quantization` (revision and quantization
optional, each part of `spec_hash`). `spec_hash` is SHA-256 over the canonical
JSON of `dimensions`, `model` (canonical) and `provider`. Pin
`EMBEDDING_MODEL_REVISION` (and optionally `EMBEDDING_MODEL_QUANTIZATION`) to
keep model versions distinct and reproducible; changing any identity field
creates a new embedding set and leaves prior sets untouched.

Default spec is `provider=deterministic`, `model=deterministic-v1`,
`dimensions=384`. The deterministic provider is strictly for development and
tests; it must not be used for semantic search quality.

Query instructions are client-side only: `EMBEDDING_QUERY_INSTRUCTION` selects
`none` or `qwen3-retrieval-v1`, whose exact rendered query format is
`Instruct: {instruction}\nQuery:{query}`. Instructions are not part of
`spec_hash` because they do not change the stored document vectors.

### Events and visibility

- `embedding.requested` (aggregate `content_chunk_set`) is emitted atomically
  with a new chunk set, chunks and `content.chunked`; the rebuild CLI also
  enqueues it for pre-existing chunk sets.
- `embeddings.completed` (aggregate `chunk_embedding_set`) is emitted atomically
  with `completed_at`; its ack handler validates the payload and logs IDs/counts
  without database access.
- Provider calls run outside any database transaction; each validated batch is
  written in its own short transaction. Partial progress is therefore durable
  while `completed_at` stays `NULL`, and search only sees embedding sets with
  `completed_at IS NOT NULL` (active and complete only). A retry resumes only
  the missing or stale-hash chunks.
- Retryable provider errors (`EMBEDDING_RATE_LIMITED` with optional `Retry-After`,
  `EMBEDDING_TIMEOUT`, `EMBEDDING_PROVIDER_UNAVAILABLE`,
  `EMBEDDING_INCOMPLETE_SET`) are retried inside the service with bounded
  exponential backoff and again by the outbox; terminal errors
  (`EMBEDDING_PROVIDER_REJECTED`, `EMBEDDING_INVALID_RESPONSE`,
  `EMBEDDING_OUTPUT_INVALID`, `EMBEDDING_INPUT_TOO_LONG`,
  `EMBEDDING_PAYLOAD_INVALID`, `EMBEDDING_SPEC_MISMATCH`,
  `EMBEDDING_PAYLOAD_MISMATCH`, `EMBEDDING_SOURCE_INVALID`) are never retried.
  Cancellation always propagates and leaves resumable state without a
  completion event.
- After an endpoint outage or worker downtime, recover by running the rebuild
  CLI: incomplete sets are not treated as done, failed events are re-enqueued,
  and pending/processing events for the same spec are skipped.

### Settings

All embedding settings are optional with safe defaults; no new environment
variables are required to run the existing suite. See `.env.example` for the
commented block and local Qwen example.

| Variable | Default | Notes |
| --- | --- | --- |
| `EMBEDDING_PROVIDER` | `deterministic` | `deterministic` or `openai_compatible` (resolved at worker startup) |
| `EMBEDDING_MODEL` | unset | defaults to `deterministic-v1` for deterministic; required for `openai_compatible` |
| `EMBEDDING_DIMENSIONS` | unset | defaults to `384` for deterministic; required for `openai_compatible` (1–16000) |
| `EMBEDDING_MODEL_REVISION` | unset | optional revision component of canonical model/identity |
| `EMBEDDING_MODEL_QUANTIZATION` | unset | optional quantization component, e.g. `f16`/`q8_0` |
| `EMBEDDING_API_MODEL` | unset | routing-only model name sent to OpenAI-compatible endpoint |
| `EMBEDDING_API_BASE_URL` | `https://api.openai.com/v1` | http(s) base URL; provider calls `{base}/embeddings` |
| `EMBEDDING_API_KEY` | unset | optional; `Authorization: Bearer` sent only when set |
| `EMBEDDING_QUERY_INSTRUCTION` | `none` | `none` or `qwen3-retrieval-v1`; unknown slug fails worker/runtime startup configuration validation |
| `EMBEDDING_BATCH_SIZE` | `32` | chunks per provider request (1–256) |
| `EMBEDDING_MAX_CONCURRENCY` | `1` | shared provider semaphore across worker events (1–64) |
| `EMBEDDING_MAX_INPUT_CHARS` | `8000` | pre-checked before any provider call (1–32000) |
| `EMBEDDING_REQUEST_TIMEOUT_SECONDS` | `30.0` | per provider call (`> 0`, ≤ 600) |
| `EMBEDDING_MAX_RETRIES` | `2` | additional in-service attempts for retryable errors (0–5) |
| `EMBEDDING_RETRY_BASE_DELAY_SECONDS` | `1.0` | exponential backoff base (`> 0`, ≤ 60) |
| `EMBEDDING_RETRY_MAX_DELAY_SECONDS` | `30.0` | backoff cap and `Retry-After` cap (`> 0`, ≤ 300, ≥ base) |

### Exact similarity search (pgvector)

`ChunkEmbeddingRepository.search_similar` performs exact cosine distance search
with pgvector's `<=>` operator (no ANN/HNSW/IVFFlat index is created). Results
are filtered to completed embedding sets matching the requested
`EmbeddingSpec`, embed rows whose `dimensions` and `chunk_content_hash` still
match the current chunk, and optionally by `knowledge_item_id`, `user_id`,
`chunk_set_id`. With `active_only=True` (default) only the active chunk set per
extraction is searched, ordered by `strategy_version DESC, created_at DESC,
id DESC`; pass `active_only=False` to search all versions. Query vectors come
from `embed_query_vector(provider, text)` using the same provider spec. Search
APIs/endpoints and RAG orchestration remain out of scope for this iteration.

### Local Qwen3-Embedding-0.6B

The local provider uses the existing `openai_compatible` HTTP adapter against
a locally served OpenAI-compatible endpoint; no in-process torch/transformers
provider is used and the test suite never downloads model weights.

Start the embedding server **before** starting the outbox worker so the first
`embedding.requested` does not burn retries against a cold endpoint:

```bash
# Option A: Hugging Face TEI (OpenAI-compatible at :8080/v1)
docker run --rm --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-embeddings-inference:cuda-latest \
  --model-id Qwen/Qwen3-Embedding-0.6B --max-client-batch-size 32
# CPU-only hosts can use the cpu-latest image instead.

# Option B: llama.cpp server (OpenAI-compatible at :8081/v1)
llama-server -m models/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --embedding --pooling last -ub 8192 --host 127.0.0.1 --port 8081
# --pooling last matches Qwen3-Embedding last-token pooling; -ub 8192 follows the
# official Qwen GGUF card. llama.cpp serves native 1024 dimensions only; keep
# EMBEDDING_DIMENSIONS=1024. For Option B set
# EMBEDDING_API_BASE_URL=http://localhost:8081/v1.

# Option C: Ollama (OpenAI-compatible at :11434/v1)
ollama pull qwen3-embedding:0.6b
ollama serve
```

Configure the application (example for TEI on port 8080):

```bash
EMBEDDING_PROVIDER=openai_compatible
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
EMBEDDING_MODEL_REVISION=main
EMBEDDING_MODEL_QUANTIZATION=f16
EMBEDDING_DIMENSIONS=1024
EMBEDDING_API_BASE_URL=http://localhost:8080/v1
EMBEDDING_QUERY_INSTRUCTION=qwen3-retrieval-v1
EMBEDDING_BATCH_SIZE=8
EMBEDDING_REQUEST_TIMEOUT_SECONDS=120.0
EMBEDDING_MAX_CONCURRENCY=1
EMBEDDING_MAX_INPUT_CHARS=8000
```

Then start the API/worker as usual (the worker builds the provider at startup
when `OUTBOX_WORKER_ENABLED=true`). `EMBEDDING_API_KEY` is optional for local
servers. If the endpoint was down for a longer period, re-enqueue unfinished
chunk sets after it is healthy:

```bash
uv run python -m memory_vault.services.embedding_rebuild \
  [--provider openai_compatible] [--model Qwen/Qwen3-Embedding-0.6B] \
  [--dimensions 1024] [--model-revision main] [--model-quantization f16] \
  [--batch-size 100]
```

Exit codes: `0` success, `1` database/enqueue failure, `2` unknown/invalid
provider/model/spec or arguments (checked before opening the database). The
CLI discovers chunk sets without a completed embedding set for the resolved
spec, keyset-paginated; incomplete sets (`completed_at IS NULL`) are still
included so new events resume them, pending/processing `embedding.requested`
events for the same `spec_hash` are skipped, and `FAILED` events are re-enqueued.
CLI defaults come from the resolved settings spec and require no API key or
base URL.

The live embedding provider test is gated by the `local_embedding` marker and
never downloads a model (for llama.cpp Option B, start the server first with
`make llama-start`):

```bash
LOCAL_EMBEDDING_BASE_URL=http://localhost:8080/v1 \
LOCAL_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B \
LOCAL_EMBEDDING_DIMENSIONS=1024 \
uv run pytest -m local_embedding tests/content/embeddings/test_local_embedding_provider.py
```

Optional env: `LOCAL_EMBEDDING_API_MODEL`, `LOCAL_EMBEDDING_API_KEY`. The test
checks finite vectors at the configured dimensions, distinct document vectors,
and that the query vector is closer to the matching document under cosine
similarity; it makes no exact-value assertions.

### Developer shortcuts (Make)

The repository includes a small POSIX `Makefile` to start the infrastructure
and a local llama.cpp embedding server without remembering flags. It never
downloads models or installs binaries.

Prerequisites:

- Docker Compose (`docker compose`), used to start postgres, redis and minio.
- `curl`, used for the readiness and health checks.
- A native `llama-server` executable on `PATH` (or set `LLAMA_BIN=...`).
- The quantized GGUF at `models/Qwen3-Embedding-0.6B-Q8_0.gguf` (~639 MB) from
  the official Hugging Face repo
  [`Qwen/Qwen3-Embedding-0.6B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF)
  (file `Qwen3-Embedding-0.6B-Q8_0.gguf`). Download it manually; `make up` never
  fetches it.

```bash
make up          # docker compose up -d (all services) + make llama-start
make down        # stop llama-server + docker compose down (volumes preserved)
make llama-start # start background llama-server on 127.0.0.1:8081
make llama-stop  # stop the managed llama-server
make llama-status
make llama-logs
make help
```

`make up` runs `docker compose up -d` for all services (postgres, redis, minio)
and then starts a native `llama-server` in the background on `127.0.0.1:8081`
using `--embedding --pooling last -ub 8192`. Readiness is bounded by a
wall-clock deadline of `LLAMA_START_TIMEOUT` seconds (including health and
warmup curl timeouts), and stopping waits up to `LLAMA_STOP_TIMEOUT` wall-clock
seconds before SIGKILL; both must be positive integers. `make down` stops the
managed server and runs `docker compose down` without `-v`, so named volumes are
preserved. Only `docker compose` reads `.env`; the Makefile itself does not
source or print secrets. Start the embedding server (or `make llama-start`)
before starting the outbox worker. Runtime files live under `.run/`
(`.run/llama-server.pid`, `.run/llama-server.log`), which is git-ignored.

| Variable | Default | Notes |
| --- | --- | --- |
| `LLAMA_BIN` | `llama-server` | native llama.cpp server binary (must exist; never installed) |
| `LLAMA_MODEL` | `models/Qwen3-Embedding-0.6B-Q8_0.gguf` | GGUF path; never auto-downloaded |
| `LLAMA_HOST` | `127.0.0.1` | bind/health host |
| `LLAMA_PORT` | `8081` | bind/health port |
| `LLAMA_EXTRA_ARGS` | empty | word-split for simple flags (e.g. `--threads 8`); model/paths stay quoted |
| `LLAMA_START_TIMEOUT` | `120` | wall-clock readiness wait in seconds (overall deadline, including curl timeouts) |
| `LLAMA_STOP_TIMEOUT` | `10` | wall-clock graceful stop wait in seconds before SIGKILL |
| `RUN_DIR` | `.run` | runtime directory for pid/log files |
| `LLAMA_PID_FILE` | `$(RUN_DIR)/llama-server.pid` | managed server pidfile |
| `LLAMA_LOG_FILE` | `$(RUN_DIR)/llama-server.log` | managed server log |
| `COMPOSE` | `docker compose` | compose command |

Override example: `make llama-start LLAMA_PORT=8082 LLAMA_EXTRA_ARGS="--threads 8"`.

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
