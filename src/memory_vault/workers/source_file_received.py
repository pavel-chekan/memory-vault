"""Outbox handler for ``source_file.received`` events.

The handler validates the payload, downloads the Telegram document into a
private temp file while hashing and bounding it, uploads the bytes to object
storage, and finally atomically marks the source file ``STORED`` and creates
its ``PDF`` knowledge item plus ``extraction.requested`` event.

No database transaction spans network, storage or filesystem I/O: one short
read transaction snapshots the row, work happens outside any transaction, and
one short locked transaction finalizes it.

Retryable worker codes documented here: ``SOURCE_FILE_BACKPRESSURE`` (writer
queue stalled past the bounded deadline), ``SOURCE_FILE_WRITER_TIMEOUT``
(writer thread still alive after the bounded finish/abort timeout; the in-use
temp file and its open descriptor are intentionally left for operator cleanup)
and ``SOURCE_FILE_MEMORY`` (retryable memory exhaustion).
"""

import asyncio
import hashlib
import io
import logging
import os
import queue
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Buffer, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, NoReturn, cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.repositories.source_files import SourceFileRepository
from memory_vault.services.outbox import PermanentOutboxError
from memory_vault.services.source_files import SourceFileService
from memory_vault.services.telegram_download import (
    TelegramFileDownloader,
    TelegramFilePermanentError,
)
from memory_vault.storage.errors import (
    StorageConfigurationError,
    StorageError,
    StoragePermanentError,
    StorageTransientError,
)
from memory_vault.storage.protocol import ObjectStorage
from memory_vault.workers.outbox_worker import OutboxEventHandler

logger = logging.getLogger(__name__)

SOURCE_FILE_SIZE_INVALID = "SOURCE_FILE_SIZE_INVALID"
SOURCE_FILE_TOO_LARGE = "SOURCE_FILE_TOO_LARGE"
SOURCE_FILE_SIGNATURE_INVALID = "SOURCE_FILE_SIGNATURE_INVALID"
UNSUPPORTED_MIME_TYPE = "UNSUPPORTED_MIME_TYPE"
TELEGRAM_FILE_TOO_LARGE = "TELEGRAM_FILE_TOO_LARGE"
TELEGRAM_FILE_UNAVAILABLE = "TELEGRAM_FILE_UNAVAILABLE"
TELEGRAM_DOWNLOAD_FAILED = "TELEGRAM_DOWNLOAD_FAILED"
STORAGE_TRANSIENT = "STORAGE_TRANSIENT"
STORAGE_PERMANENT = "STORAGE_PERMANENT"
STORAGE_CONFIGURATION_ERROR = "STORAGE_CONFIGURATION_ERROR"
SOURCE_FILE_MEMORY = "SOURCE_FILE_MEMORY"
SOURCE_FILE_BACKPRESSURE = "SOURCE_FILE_BACKPRESSURE"
SOURCE_FILE_WRITER_TIMEOUT = "SOURCE_FILE_WRITER_TIMEOUT"
PROCESSING_ABANDONED = "PROCESSING_ABANDONED"

PDF_MIME_TYPE = "application/pdf"
_PDF_SIGNATURE = b"%PDF-"
_BOM_PREFIX = b"\xef\xbb\xbf"

_WRITER_QUEUE_MAX_CHUNKS = 4
_WRITER_QUEUE_PUT_TIMEOUT = 0.05
# Total per-write backpressure deadline. Well under the default 20 s outbox
# lease heartbeat (lease 60 s / 3): under a disk stall write() blocks the
# event loop at most this long before raising a retryable error. A bounded
# stall is the accepted trade-off for keeping aiogram download_file().
_WRITER_BACKPRESSURE_DEADLINE_SECONDS = 3.0
# Bounded drain+join wait for finish()/abort(), also well under the heartbeat.
_WRITER_SHUTDOWN_TIMEOUT_SECONDS = 3.0
_WRITER_SHUTDOWN_OUTER_MARGIN_SECONDS = 0.5
_WRITER_SENTINEL = object()


class SourceFileMemoryError(Exception):
    """Retryable worker memory exhaustion with a dedicated code."""

    code = SOURCE_FILE_MEMORY

    def __init__(self, message: str = "out of memory while storing source file") -> None:
        self.message = message
        super().__init__(f"{self.code}: {message}")


class SourceFileBackpressureError(Exception):
    """Retryable error: writer queue did not drain within the total deadline."""

    code = SOURCE_FILE_BACKPRESSURE

    def __init__(
        self,
        message: str = "temp-file writer backpressure deadline exceeded",
    ) -> None:
        self.message = message
        super().__init__(f"{self.code}: {message}")


class SourceFileWriterTimeoutError(Exception):
    """Retryable error: writer thread did not stop within the bounded timeout.

    The in-use temp file is intentionally left behind for operator cleanup when
    the writer thread is still alive.
    """

    code = SOURCE_FILE_WRITER_TIMEOUT

    def __init__(
        self,
        message: str = "temp-file writer did not stop within the bounded timeout",
    ) -> None:
        self.message = message
        super().__init__(f"{self.code}: {message}")


class _WriterShutdownTimeout(Exception):
    """Internal marker that finish() could not join the writer thread in time."""


class _TempFileWriteError(Exception):
    """Non-OSError marker for temp-file writer failures.

    Kept distinct from OSError so the aiogram downloader cannot misclassify a
    spool write failure as a transient Telegram download error.
    """


def _source_file_id(event: OutboxEvent) -> uuid.UUID:
    payload = event.payload

    if not isinstance(payload, dict):
        raise PermanentOutboxError(f"Outbox event {event.id} has a non-object payload")

    raw_id = payload.get("source_file_id")

    if not isinstance(raw_id, str):
        raise PermanentOutboxError(
            f"Outbox event {event.id} payload has no string 'source_file_id'"
        )

    try:
        source_file_id = uuid.UUID(raw_id)
    except ValueError as exc:
        raise PermanentOutboxError(
            f"Outbox event {event.id} payload has an invalid 'source_file_id': {raw_id!r}"
        ) from exc

    if source_file_id != event.aggregate_id:
        raise PermanentOutboxError(
            f"Outbox event {event.id} 'source_file_id' {source_file_id} "
            f"does not match aggregate_id {event.aggregate_id}"
        )

    return source_file_id


@dataclass(frozen=True, slots=True)
class _SourceFileSnapshot:
    id: uuid.UUID
    status: SourceFileStatus
    storage_key: str
    telegram_file_id: str
    original_filename: str | None
    declared_mime_type: str | None
    declared_size_bytes: int | None


def _snapshot(row: SourceFile) -> _SourceFileSnapshot:
    return _SourceFileSnapshot(
        id=row.id,
        status=row.status,
        storage_key=row.storage_key,
        telegram_file_id=row.telegram_file_id,
        original_filename=row.original_filename,
        declared_mime_type=row.declared_mime_type,
        declared_size_bytes=row.declared_size_bytes,
    )


class _SourceObjectTooLarge(Exception):
    """Raised by the bounded writer when the download exceeds the limit."""


class _BoundedHashingWriter(io.RawIOBase):
    """Streaming sink with bounded queue and background disk writer thread.

    ``BinaryIO.write`` is a synchronous callback invoked by aiogram on the
    event loop. Chunks are enqueued into a small bounded queue (at most
    ``_WRITER_QUEUE_MAX_CHUNKS``) and written incrementally to the temp file
    by a dedicated thread, so memory stays bounded while the temp file grows
    during the download.

    Backpressure is bounded by a total deadline
    (``_WRITER_BACKPRESSURE_DEADLINE_SECONDS``): a stalled writer raises the
    retryable ``SourceFileBackpressureError`` instead of blocking the event
    loop indefinitely. That bounded stall is the accepted trade-off for
    keeping aiogram's public ``download_file(destination=...)`` API.
    """

    def __init__(self, target: BinaryIO, max_bytes: int) -> None:
        self._target = target
        self._max_bytes = max_bytes
        self._hasher = hashlib.sha256()
        self._queue: queue.Queue[bytes | object] = queue.Queue(maxsize=_WRITER_QUEUE_MAX_CHUNKS)
        self._error: BaseException | None = None
        self._abort = False
        self._thread_started = True
        self._buffer_lock = threading.Lock()
        self._buffered_bytes = 0
        self._thread = threading.Thread(
            target=self._run_writer,
            name="source-file-spool-writer",
            daemon=True,
        )
        self._thread.start()
        self.bytes_written = 0

    @property
    def buffered_bytes(self) -> int:
        with self._buffer_lock:
            return self._buffered_bytes

    def writable(self) -> bool:
        return True

    def write(self, b: Buffer, /) -> int:
        data = bytes(b)
        if not data:
            return 0
        if self.bytes_written + len(data) > self._max_bytes:
            raise _SourceObjectTooLarge(
                f"download exceeds maximum object size of {self._max_bytes} bytes"
            )
        with self._buffer_lock:
            self._buffered_bytes += len(data)
        try:
            self._enqueue(data)
        except BaseException:
            with self._buffer_lock:
                self._buffered_bytes -= len(data)
            raise
        self._hasher.update(data)
        self.bytes_written += len(data)
        return len(data)

    def _raise_writer_error(self) -> NoReturn:
        error = self._error
        assert error is not None
        if isinstance(error, MemoryError):
            raise error
        if isinstance(error, (_TempFileWriteError, _SourceObjectTooLarge)):
            raise error
        raise _TempFileWriteError(f"temp-file write failed ({type(error).__name__})") from error

    def _enqueue(self, data: bytes) -> None:
        deadline = time.monotonic() + _WRITER_BACKPRESSURE_DEADLINE_SECONDS
        while True:
            if self._error is not None:
                self._raise_writer_error()
            if not self._thread.is_alive():
                raise _TempFileWriteError("spool writer thread stopped unexpectedly")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SourceFileBackpressureError(
                    f"writer queue did not drain within "
                    f"{_WRITER_BACKPRESSURE_DEADLINE_SECONDS:.1f}s"
                )
            try:
                self._queue.put(data, timeout=min(_WRITER_QUEUE_PUT_TIMEOUT, remaining))
                return
            except queue.Full:
                continue

    def _run_writer(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=_WRITER_QUEUE_PUT_TIMEOUT)
            except queue.Empty:
                if self._abort and self._queue.empty():
                    return
                continue
            except BaseException as exc:
                if self._error is None:
                    self._error = exc
                return
            if item is _WRITER_SENTINEL:
                return
            assert isinstance(item, bytes)
            try:
                if self._abort or self._error is not None:
                    continue
                try:
                    written = self._target.write(item)
                except BaseException as exc:
                    if self._error is None:
                        self._error = exc
                    continue
                if written is not None and written != len(item):
                    if self._error is None:
                        self._error = OSError("short write while spooling downloaded file")
            finally:
                with self._buffer_lock:
                    self._buffered_bytes -= len(item)

    def flush(self) -> None:
        # Queued writes are drained by the writer thread; do not join per chunk.
        return None

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def _shutdown(self, timeout: float) -> bool:
        """Try to enqueue the sentinel and join the writer within ``timeout``."""
        if not self._thread_started:
            return True
        deadline = time.monotonic() + timeout
        while self._thread.is_alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                self._queue.put(
                    _WRITER_SENTINEL,
                    timeout=min(_WRITER_QUEUE_PUT_TIMEOUT, remaining),
                )
                break
            except queue.Full:
                continue
        remaining = max(0.0, deadline - time.monotonic())
        self._thread.join(timeout=remaining)
        finished = not self._thread.is_alive()
        if finished:
            self._thread_started = False
        return finished

    def request_abort(self) -> None:
        self._abort = True

    def finish(self, timeout: float | None = None) -> tuple[int, str]:
        """Drain queued chunks, join the writer, return size/hash.

        Runs in a worker thread (callers use ``asyncio.to_thread``/
        ``run_in_executor``). Raises ``_WriterShutdownTimeout`` when the writer
        thread is still alive after ``timeout``; on a writer error raises the
        classified error.
        """
        effective_timeout = _WRITER_SHUTDOWN_TIMEOUT_SECONDS if timeout is None else timeout
        if not self._shutdown(effective_timeout):
            self._abort = True
            raise _WriterShutdownTimeout(
                f"writer thread did not stop within {effective_timeout:.1f}s"
            )
        if self._error is not None:
            self._raise_writer_error()
        return self.bytes_written, self.hexdigest()

    def abort(self, timeout: float | None = None) -> bool:
        """Request abort and join the writer thread within ``timeout``.

        Returns whether the thread stopped. Callers must not close/unlink the
        temp file when this returns ``False`` (the thread is still writing).
        """
        self._abort = True
        effective_timeout = _WRITER_SHUTDOWN_TIMEOUT_SECONDS if timeout is None else timeout
        return self._shutdown(effective_timeout)


def _close_fd_quietly(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _unlink_temp_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed to remove temp file %s: %s", path, exc)


def _open_temp_for_read(path: Path) -> BinaryIO:
    return path.open("rb")


def _has_pdf_signature(path: Path) -> bool:
    with path.open("rb") as handle:
        head = handle.read(len(_BOM_PREFIX) + len(_PDF_SIGNATURE))
    if head.startswith(_BOM_PREFIX):
        head = head[len(_BOM_PREFIX) :]
    return head.startswith(_PDF_SIGNATURE)


async def _await_thread_call_bounded(
    func: Callable[[], Any],
    *,
    timeout_seconds: float,
) -> tuple[bool, Any, BaseException | None, bool]:
    """Run ``func`` in a thread and wait at most ``timeout_seconds`` seconds.

    Cancellation is absorbed while waiting so cleanup cannot be interrupted
    midway; the returned ``cancelled`` flag lets callers re-raise it after the
    bounded wait. Returns ``(completed, result, error, cancelled)``.
    """
    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(None, func)
    deadline = loop.time() + timeout_seconds
    cancelled = False
    while not future.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        try:
            await asyncio.wait_for(asyncio.shield(future), timeout=remaining)
        except TimeoutError:
            if not future.done():
                break
        except asyncio.CancelledError:
            cancelled = True
            continue
        except BaseException:
            break
    if not future.done() or future.cancelled():
        return (False, None, None, cancelled)
    error = future.exception()
    if error is not None:
        return (True, None, error, cancelled)
    return (True, future.result(), None, cancelled)


async def _read_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    source_file_id: uuid.UUID,
) -> _SourceFileSnapshot | None:
    async with session_factory(expire_on_commit=False) as session:
        async with session.begin():
            row = await SourceFileRepository(session).get_by_id(source_file_id)
            return None if row is None else _snapshot(row)


async def _persist_failed(
    session_factory: async_sessionmaker[AsyncSession],
    source_file_id: uuid.UUID,
    *,
    code: str,
    message: str,
) -> None:
    async with session_factory() as session:
        async with session.begin():
            repo = SourceFileRepository(session)
            row = await repo.get_for_update(source_file_id)
            if row is None or row.status is not SourceFileStatus.PENDING:
                return
            await repo.mark_failed(source_file_id, error_code=code, error_message=message)


async def _best_effort_delete(storage: ObjectStorage, key: str) -> None:
    try:
        await storage.delete(key)
    except Exception as exc:
        # Cleanup is best-effort: the deterministic key is overwritten on a
        # retry, and the orphan cleanup CLI sweeps leftovers.
        logger.warning("Best-effort object delete failed for key %s: %s", key, exc)


def create_source_file_received_handler(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    storage: ObjectStorage,
    downloader: TelegramFileDownloader,
    max_object_bytes: int,
    temp_dir: Path | None = None,
) -> OutboxEventHandler:
    async def fail_terminal(
        source_file_id: uuid.UUID,
        storage_key: str,
        *,
        code: str,
        message: str,
    ) -> NoReturn:
        await _persist_failed(
            session_factory,
            source_file_id,
            code=code,
            message=message,
        )
        raise PermanentOutboxError(f"{code}: {message}", code=code)

    async def handle_source_file_received(event: OutboxEvent) -> None:
        source_file_id = _source_file_id(event)
        snapshot = await _read_snapshot(session_factory, source_file_id)

        if snapshot is None:
            logger.warning(
                "Source file %s for outbox event %s no longer exists",
                source_file_id,
                event.id,
            )
            return

        if snapshot.status is SourceFileStatus.STORED:
            logger.info("Source file %s is already STORED; nothing to do", source_file_id)
            return

        if snapshot.status is SourceFileStatus.FAILED:
            logger.info(
                "Source file %s is already FAILED; removing any stored object",
                source_file_id,
            )
            await _best_effort_delete(storage, snapshot.storage_key)
            return

        declared_size = snapshot.declared_size_bytes
        # Defensive: the DB CHECK forbids declared_size_bytes <= 0; this
        # guard protects against out-of-band/corrupt rows.
        if declared_size is not None and declared_size <= 0:
            await fail_terminal(
                source_file_id,
                snapshot.storage_key,
                code=SOURCE_FILE_SIZE_INVALID,
                message=f"declared size {declared_size} is not positive",
            )

        if declared_size is not None and declared_size > max_object_bytes:
            await fail_terminal(
                source_file_id,
                snapshot.storage_key,
                code=SOURCE_FILE_TOO_LARGE,
                message=f"declared size {declared_size} exceeds limit {max_object_bytes}",
            )

        if (
            snapshot.declared_mime_type is not None
            and snapshot.declared_mime_type.lower() != PDF_MIME_TYPE
        ):
            await fail_terminal(
                source_file_id,
                snapshot.storage_key,
                code=UNSUPPORTED_MIME_TYPE,
                message=f"declared MIME type {snapshot.declared_mime_type!r} is not PDF",
            )

        temp_path: Path | None = None
        file_target: BinaryIO | None = None
        writer: _BoundedHashingWriter | None = None
        writer_stuck = False
        try:
            try:
                raw_fd, raw_path = tempfile.mkstemp(
                    prefix=f"source-{source_file_id}-",
                    suffix=".part",
                    dir=temp_dir,
                )
                temp_path = Path(raw_path)
                try:
                    # Unbuffered writes make incremental disk growth visible
                    # immediately during the download.
                    file_target = os.fdopen(raw_fd, "wb", buffering=0)
                except BaseException:
                    _close_fd_quietly(raw_fd)
                    raise

                writer = _BoundedHashingWriter(file_target, max_object_bytes)
                try:
                    await downloader.download(
                        snapshot.telegram_file_id,
                        cast(BinaryIO, writer),
                    )
                except _SourceObjectTooLarge as exc:
                    await fail_terminal(
                        source_file_id,
                        snapshot.storage_key,
                        code=SOURCE_FILE_TOO_LARGE,
                        message=str(exc),
                    )
                except TelegramFilePermanentError as exc:
                    await fail_terminal(
                        source_file_id,
                        snapshot.storage_key,
                        code=exc.code,
                        message=exc.message or exc.code,
                    )

                active_writer = writer
                (
                    finish_completed,
                    finish_result,
                    finish_error,
                    finish_cancelled,
                ) = await _await_thread_call_bounded(
                    lambda: active_writer.finish(_WRITER_SHUTDOWN_TIMEOUT_SECONDS),
                    timeout_seconds=(
                        _WRITER_SHUTDOWN_TIMEOUT_SECONDS + _WRITER_SHUTDOWN_OUTER_MARGIN_SECONDS
                    ),
                )
                if finish_cancelled:
                    raise asyncio.CancelledError
                if not finish_completed:
                    active_writer.request_abort()
                    writer_stuck = True
                    logger.warning(
                        "Temp-file writer for source file %s did not stop within %.1f s; "
                        "leaving temp file %s for operator cleanup",
                        source_file_id,
                        _WRITER_SHUTDOWN_TIMEOUT_SECONDS,
                        temp_path,
                    )
                    raise SourceFileWriterTimeoutError()
                if finish_error is not None:
                    if isinstance(finish_error, _WriterShutdownTimeout):
                        writer_stuck = True
                        logger.warning(
                            "Temp-file writer for source file %s did not stop within "
                            "%.1f s; leaving temp file %s for operator cleanup",
                            source_file_id,
                            _WRITER_SHUTDOWN_TIMEOUT_SECONDS,
                            temp_path,
                        )
                        raise SourceFileWriterTimeoutError() from finish_error
                    raise finish_error
                actual_size, sha256_hex = finish_result
                writer = None
                assert file_target is not None
                file_target.close()
                file_target = None

                if actual_size <= 0:
                    await fail_terminal(
                        source_file_id,
                        snapshot.storage_key,
                        code=SOURCE_FILE_SIZE_INVALID,
                        message="downloaded file is empty",
                    )

                if actual_size > max_object_bytes:  # pragma: no cover - writer enforces the cap
                    await fail_terminal(
                        source_file_id,
                        snapshot.storage_key,
                        code=SOURCE_FILE_TOO_LARGE,
                        message=f"downloaded size {actual_size} exceeds limit {max_object_bytes}",
                    )

                if not _has_pdf_signature(temp_path):
                    await fail_terminal(
                        source_file_id,
                        snapshot.storage_key,
                        code=SOURCE_FILE_SIGNATURE_INVALID,
                        message="downloaded file is missing the %PDF- signature",
                    )

                # No terminal validation remains after a successful PUT. Retries
                # overwrite the deterministic key; FAILED-row handling and the
                # cleanup CLI remove abandoned objects. If a terminal check is
                # ever added after this point, delete the key best-effort first.
                try:
                    with _open_temp_for_read(temp_path) as upload_stream:
                        await storage.put_stream(
                            snapshot.storage_key,
                            upload_stream,
                            content_type=PDF_MIME_TYPE,
                            expected_size=actual_size,
                        )
                except StorageTransientError as exc:
                    logger.warning(
                        "Transient storage failure storing source file %s: %s",
                        source_file_id,
                        exc,
                    )
                    raise
                except StorageConfigurationError as exc:
                    await fail_terminal(
                        source_file_id,
                        snapshot.storage_key,
                        code=STORAGE_CONFIGURATION_ERROR,
                        message=str(exc),
                    )
                except (StoragePermanentError, StorageError) as exc:
                    await fail_terminal(
                        source_file_id,
                        snapshot.storage_key,
                        code=STORAGE_PERMANENT,
                        message=str(exc),
                    )

                async with session_factory(expire_on_commit=False) as session:
                    async with session.begin():
                        finalized = await SourceFileService(session).finalize_stored(
                            source_file_id,
                            detected_mime_type=PDF_MIME_TYPE,
                            actual_size_bytes=actual_size,
                            sha256=sha256_hex,
                        )

                if finalized is None:
                    logger.info(
                        "Source file %s was already finalized; no changes made",
                        source_file_id,
                    )
                else:
                    logger.info(
                        "Stored source file %s (%s bytes)",
                        source_file_id,
                        actual_size,
                    )
            except SourceFileBackpressureError as exc:
                # Retryable: leave the SourceFile PENDING for outbox retry.
                logger.warning(
                    "Temp-file writer backpressure for source file %s; retrying later: %s",
                    source_file_id,
                    exc,
                )
                raise
            except SourceFileWriterTimeoutError as exc:
                # Retryable: writer thread still alive; temp file left for
                # operator cleanup by the finally block below.
                logger.warning(
                    "Temp-file writer did not stop for source file %s; "
                    "leaving temp file %s for operator cleanup: %s",
                    source_file_id,
                    temp_path,
                    exc,
                )
                raise
            except _TempFileWriteError as exc:
                # Temp-file write failures (including ENOSPC/EDQUOT) are
                # terminal configuration errors: retrying unchanged disk
                # configuration would hide the misconfiguration.
                await fail_terminal(
                    source_file_id,
                    snapshot.storage_key,
                    code=STORAGE_CONFIGURATION_ERROR,
                    message=str(exc),
                )
            except OSError as exc:
                # Temp-file creation/read/close failures (including
                # ENOSPC/EDQUOT) are terminal for the same reason.
                await fail_terminal(
                    source_file_id,
                    snapshot.storage_key,
                    code=STORAGE_CONFIGURATION_ERROR,
                    message=f"temporary file operation failed ({type(exc).__name__})",
                )
            except MemoryError as exc:
                # Memory pressure is environmental/transient: leave the row
                # PENDING and let the outbox retry with backoff.
                logger.warning(
                    "Out of memory storing source file %s; retrying later",
                    source_file_id,
                )
                raise SourceFileMemoryError() from exc
        finally:
            active_exception = sys.exc_info()[0] is not None
            cleanup_safe = True
            cleanup_cancelled = False
            if writer is not None:
                if writer_stuck:
                    writer.request_abort()
                    cleanup_safe = False
                else:
                    writer_to_stop = writer
                    (
                        abort_completed,
                        abort_result,
                        _abort_error,
                        abort_cancelled,
                    ) = await _await_thread_call_bounded(
                        lambda: writer_to_stop.abort(_WRITER_SHUTDOWN_TIMEOUT_SECONDS),
                        timeout_seconds=(
                            _WRITER_SHUTDOWN_TIMEOUT_SECONDS + _WRITER_SHUTDOWN_OUTER_MARGIN_SECONDS
                        ),
                    )
                    cleanup_cancelled = abort_cancelled
                    if not abort_completed:
                        writer_to_stop.request_abort()
                        cleanup_safe = False
                    elif isinstance(abort_result, bool) and not abort_result:
                        cleanup_safe = False
                if not cleanup_safe:
                    logger.warning(
                        "Temp-file writer for source file %s is still running; "
                        "leaving temp file %s and its open descriptor for operator cleanup",
                        source_file_id,
                        temp_path,
                    )
            if cleanup_safe:
                if file_target is not None:
                    try:
                        file_target.close()
                    except OSError as exc:
                        logger.warning("Failed to close temp file target: %s", exc)
                    file_target = None
                if temp_path is not None:
                    _unlink_temp_file(temp_path)
            if cleanup_cancelled and not active_exception:
                raise asyncio.CancelledError

    return handle_source_file_received
