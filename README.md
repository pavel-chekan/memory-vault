# memory-vault
Personal AI memory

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
