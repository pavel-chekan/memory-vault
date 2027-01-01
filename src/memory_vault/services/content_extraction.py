import asyncio
import hashlib
import logging
import os
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, BinaryIO

from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.content import normalize
from memory_vault.content.extraction import (
    ContentExtractor,
    EmptyExtractionResult,
    ExtractionError,
    ExtractionResult,
    ExtractionStatus,
    RetryableExtractionError,
    StoredPdfInput,
    TerminalExtractionError,
    TextExtractor,
    TextInput,
    WebPageInput,
)
from memory_vault.content.extraction.pdf import MAX_PDF_BYTES, PdfExtractor
from memory_vault.content.extraction.web import WebPageExtractor
from memory_vault.models.knowledge_item import KnowledgeSourceType
from memory_vault.models.source_file import SourceFileStatus
from memory_vault.repositories.content_extractions import ContentExtractionRepository
from memory_vault.repositories.knowledge_items import KnowledgeItemRepository
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.repositories.source_files import SourceFileRepository
from memory_vault.services.content_chunking import (
    CHUNKING_REQUESTED_EVENT_TYPE,
    CONTENT_EXTRACTION_AGGREGATE_TYPE,
    build_chunking_requested_payload,
)
from memory_vault.services.outbox import PermanentOutboxError
from memory_vault.storage.errors import (
    StorageConfigurationError,
    StorageError,
    StorageObjectNotFound,
    StoragePermanentError,
    StorageTransientError,
)
from memory_vault.storage.protocol import ObjectStorage

EXTRACTION_REQUESTED_EVENT_TYPE = "extraction.requested"
KNOWLEDGE_ITEM_AGGREGATE_TYPE = "knowledge_item"
UNSUPPORTED_SOURCE_TYPE_CODE = "UNSUPPORTED_SOURCE_TYPE"
TEMP_FILE_WRITE_TIMEOUT_CODE = "TEMP_FILE_WRITE_TIMEOUT"
# Retryable extraction codes documented here: STORAGE_TRANSIENT,
# TEMP_FILE_WRITE_TIMEOUT (in-flight temp write still running at the bounded
# timeout; temp file and open descriptor are left for operator cleanup) and
# PDF_IO_ERROR (stored temp PDF read error).
# Bounded wait for an in-flight temp-file write (offloaded executor).
# Well under the default 20 s outbox lease heartbeat; on expiry the write
# may still be running, so callers leave the temp file for operator cleanup.
TEMP_WRITE_JOIN_TIMEOUT_SECONDS = 3.0

logger = logging.getLogger(__name__)


class ContentExtractionOutcome(StrEnum):
    PERSISTED = "PERSISTED"
    ALREADY_EXISTS = "ALREADY_EXISTS"
    ITEM_MISSING = "ITEM_MISSING"


@dataclass(frozen=True, slots=True)
class ContentExtractionResult:
    outcome: ContentExtractionOutcome
    status: ExtractionStatus | None = None


@dataclass(frozen=True, slots=True)
class _StoredSourceFile:
    id: uuid.UUID
    user_id: uuid.UUID
    status: SourceFileStatus
    storage_key: str
    original_filename: str | None
    detected_mime_type: str | None
    actual_size_bytes: int | None
    sha256: str | None


@dataclass(frozen=True, slots=True)
class _ExtractionSource:
    knowledge_item_id: uuid.UUID
    source_type: KnowledgeSourceType
    source_id: uuid.UUID
    content: str
    title: str | None
    stored_pdf: _StoredSourceFile | None = None


_EXTRACTORS: dict[KnowledgeSourceType, ContentExtractor[Any]] = {
    KnowledgeSourceType.TELEGRAM_MESSAGE: TextExtractor(),
    KnowledgeSourceType.URL: WebPageExtractor(),
    KnowledgeSourceType.PDF: PdfExtractor(),
}

_INPUT_BUILDERS: dict[
    KnowledgeSourceType,
    Callable[[_ExtractionSource], TextInput | WebPageInput],
] = {
    KnowledgeSourceType.TELEGRAM_MESSAGE: lambda source: TextInput(
        text=source.content, title=source.title
    ),
    KnowledgeSourceType.URL: lambda source: WebPageInput(url=source.content),
}


def _open_temp_file(fd: int) -> BinaryIO:
    return os.fdopen(fd, "wb")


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


async def _wait_for_write_future(
    future: asyncio.Future[Any],
    *,
    timeout_seconds: float | None = None,
) -> bool:
    """Wait for an offloaded write, bounded by ``timeout_seconds``.

    A cancelled executor future does not stop the worker thread, so closing or
    unlinking the temp file before it completes could race with the write.
    Further cancellations are absorbed while waiting; returns ``True`` if the
    write finished within the deadline, ``False`` if it is still running (the
    caller must then leave the temp file/descriptor for operator cleanup).
    """
    effective_timeout = (
        TEMP_WRITE_JOIN_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    )
    loop = asyncio.get_running_loop()
    deadline = loop.time() + effective_timeout
    while not future.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False
        try:
            await asyncio.wait_for(asyncio.shield(future), timeout=remaining)
        except TimeoutError:
            return future.done()
        except asyncio.CancelledError:
            continue
        except BaseException:
            break
    if future.done() and not future.cancelled():
        future.exception()
    return future.done()


class ContentExtractionService:
    def __init__(
        self,
        session: AsyncSession,
        *,
        storage: ObjectStorage | None = None,
        temp_dir: Path | None = None,
    ) -> None:
        self.session = session
        self.storage = storage
        self.temp_dir = temp_dir
        self.knowledge_items = KnowledgeItemRepository(session)
        self.extractions = ContentExtractionRepository(session)
        self.source_files = SourceFileRepository(session)
        self.outbox = OutboxRepository(session)

    async def extract_for_item(self, knowledge_item_id: uuid.UUID) -> ContentExtractionResult:
        """Extract and persist content for a knowledge item.

        The work spans three phases: a short read transaction, extraction
        outside any transaction, then a short write transaction. The ORM item
        is copied into a plain object inside the read transaction so no ORM
        instance is used after that block ends.
        """
        async with self.session.begin():
            item = await self.knowledge_items.get_by_id(knowledge_item_id)

            if item is None:
                return ContentExtractionResult(ContentExtractionOutcome.ITEM_MISSING)

            source = _ExtractionSource(
                knowledge_item_id=item.id,
                source_type=item.source_type,
                source_id=item.source_id,
                content=item.content,
                title=item.title,
            )
            extractor = _EXTRACTORS.get(source.source_type)

            if extractor is not None:
                existing = await self.extractions.get_terminal(
                    knowledge_item_id=source.knowledge_item_id,
                    extractor_type=extractor.extractor_type,
                    extractor_version=extractor.version,
                )
                if existing is not None:
                    return ContentExtractionResult(
                        ContentExtractionOutcome.ALREADY_EXISTS,
                        existing.status,
                    )

                if source.source_type is KnowledgeSourceType.PDF:
                    source_file = await self.source_files.get_by_id(source.source_id)
                    if source_file is not None and source_file.user_id == item.user_id:
                        source = replace(
                            source,
                            stored_pdf=_StoredSourceFile(
                                id=source_file.id,
                                user_id=source_file.user_id,
                                status=source_file.status,
                                storage_key=source_file.storage_key,
                                original_filename=source_file.original_filename,
                                detected_mime_type=source_file.detected_mime_type,
                                actual_size_bytes=source_file.actual_size_bytes,
                                sha256=source_file.sha256,
                            ),
                        )

        if extractor is None:
            error = TerminalExtractionError(
                UNSUPPORTED_SOURCE_TYPE_CODE,
                f"no extractor is wired for source type {source.source_type.value}",
            )
            await self._persist_failure(source, None, error)
            raise PermanentOutboxError(str(error), code=error.code) from error

        try:
            if source.source_type is KnowledgeSourceType.PDF:
                result = await self._extract_pdf(source, extractor)
            else:
                source_input = _INPUT_BUILDERS[source.source_type](source)
                result = await extractor.extract(source_input)
        except asyncio.CancelledError:
            raise
        except TerminalExtractionError as exc:
            await self._persist_failure(source, extractor, exc)
            raise PermanentOutboxError(str(exc), code=exc.code) from exc
        except RetryableExtractionError as exc:
            await self._persist_failure(source, extractor, exc)
            raise
        except ExtractionError as exc:
            await self._persist_failure(source, extractor, exc)
            raise

        async with self.session.begin():
            if isinstance(result, EmptyExtractionResult):
                row = await self.extractions.create_terminal_if_absent(
                    knowledge_item_id=source.knowledge_item_id,
                    extractor_type=extractor.extractor_type,
                    extractor_version=extractor.version,
                    status=ExtractionStatus.EMPTY,
                    title=None,
                    content=None,
                    content_hash=None,
                    extraction_metadata=result.metadata,
                    empty_reason=result.reason,
                )
            else:
                normalized = normalize(result.content)
                row = await self.extractions.create_terminal_if_absent(
                    knowledge_item_id=source.knowledge_item_id,
                    extractor_type=extractor.extractor_type,
                    extractor_version=extractor.version,
                    status=ExtractionStatus.SUCCESS,
                    title=result.title,
                    content=normalized.content,
                    content_hash=normalized.content_hash,
                    extraction_metadata=result.metadata,
                    empty_reason=None,
                )

            if row is not None:
                if row.status is ExtractionStatus.SUCCESS and extractor is not None:
                    await self.outbox.create(
                        event_type=CHUNKING_REQUESTED_EVENT_TYPE,
                        aggregate_type=CONTENT_EXTRACTION_AGGREGATE_TYPE,
                        aggregate_id=row.id,
                        payload=build_chunking_requested_payload(
                            content_extraction_id=row.id,
                            knowledge_item_id=source.knowledge_item_id,
                        ),
                    )
                return ContentExtractionResult(
                    ContentExtractionOutcome.PERSISTED,
                    row.status,
                )

            existing = await self.extractions.get_terminal(
                knowledge_item_id=source.knowledge_item_id,
                extractor_type=extractor.extractor_type,
                extractor_version=extractor.version,
            )
            if existing is not None:
                return ContentExtractionResult(
                    ContentExtractionOutcome.ALREADY_EXISTS,
                    existing.status,
                )

            raise RuntimeError(
                "terminal extraction insert lost its race but no terminal row is visible"
            )

    async def _extract_pdf(
        self,
        source: _ExtractionSource,
        extractor: ContentExtractor[Any],
    ) -> ExtractionResult | EmptyExtractionResult:
        temp_path: Path | None = None
        try:
            stored_pdf, temp_path = await self._prepare_stored_pdf(source)
            return await extractor.extract(stored_pdf)
        finally:
            if temp_path is not None:
                # Short syscall: unlink synchronously in finally so no await can
                # be cancelled between close and unlink.
                _unlink_temp_file(temp_path)

    async def _prepare_stored_pdf(
        self,
        source: _ExtractionSource,
    ) -> tuple[StoredPdfInput, Path]:
        stored = source.stored_pdf

        if stored is None:
            raise TerminalExtractionError(
                "SOURCE_FILE_MISSING",
                f"knowledge item {source.knowledge_item_id} has no source file",
            )

        if stored.status is not SourceFileStatus.STORED:
            raise TerminalExtractionError(
                "SOURCE_FILE_NOT_STORED",
                f"source file {stored.id} has status {stored.status.value}",
            )

        size_bytes = stored.actual_size_bytes
        sha256 = stored.sha256
        mime_type = stored.detected_mime_type

        if size_bytes is None or sha256 is None or mime_type is None:
            raise TerminalExtractionError(
                "SOURCE_FILE_CORRUPTED",
                f"stored source file {stored.id} is missing integrity metadata",
            )

        if size_bytes > MAX_PDF_BYTES:
            raise TerminalExtractionError("PDF_TOO_LARGE", "PDF exceeds MAX_PDF_BYTES")

        if self.storage is None:
            raise TerminalExtractionError(
                "STORAGE_CONFIGURATION_ERROR",
                "object storage is not configured",
            )

        temp_path: Path | None = None
        success = False
        cleanup_safe = True
        try:
            # Short syscalls (mkstemp/open/close/unlink) run synchronously on
            # the event-loop thread before/after awaits, so no raw fd or file
            # object is ever handed to an awaitable executor call. Only the
            # long chunk writes are offloaded.
            fd, raw_path = tempfile.mkstemp(
                prefix=f"extract-{source.knowledge_item_id}-",
                suffix=".pdf",
                dir=self.temp_dir,
            )
            temp_path = Path(raw_path)

            try:
                target = _open_temp_file(fd)
            except BaseException:
                _close_fd_quietly(fd)
                raise

            body_error: BaseException | None = None
            pending_write: asyncio.Future[Any] | None = None
            write_stalled = False
            try:
                hasher = hashlib.sha256()
                written = 0
                try:
                    async with self.storage.open_stream(stored.storage_key) as reader:
                        async for chunk in reader.iter_chunks():
                            written += len(chunk)
                            if written > MAX_PDF_BYTES or written > size_bytes:
                                raise TerminalExtractionError(
                                    "SOURCE_FILE_CORRUPTED",
                                    "stored object exceeds its recorded size",
                                )
                            hasher.update(chunk)
                            loop = asyncio.get_running_loop()
                            write_future = loop.run_in_executor(
                                None,
                                target.write,
                                chunk,
                            )
                            pending_write = write_future
                            timeout_cm = asyncio.timeout(TEMP_WRITE_JOIN_TIMEOUT_SECONDS)
                            try:
                                async with timeout_cm:
                                    await asyncio.shield(write_future)
                            except TimeoutError as exc:
                                if timeout_cm.expired():
                                    write_stalled = True
                                    raise RetryableExtractionError(
                                        TEMP_FILE_WRITE_TIMEOUT_CODE,
                                        "temporary file write did not finish within "
                                        f"{TEMP_WRITE_JOIN_TIMEOUT_SECONDS:.1f}s",
                                    ) from exc
                                pending_write = None
                                raise
                            except asyncio.CancelledError:
                                raise
                            except BaseException:
                                pending_write = None
                                raise
                            pending_write = None
                except StorageObjectNotFound as exc:
                    raise TerminalExtractionError("SOURCE_OBJECT_MISSING", str(exc)) from exc
                except StorageTransientError as exc:
                    raise RetryableExtractionError("STORAGE_TRANSIENT", str(exc)) from exc
                except StorageConfigurationError as exc:
                    raise TerminalExtractionError(
                        "STORAGE_CONFIGURATION_ERROR",
                        str(exc),
                    ) from exc
                except (StoragePermanentError, StorageError) as exc:
                    raise TerminalExtractionError("STORAGE_PERMANENT", str(exc)) from exc
            except BaseException as exc:
                body_error = exc
                raise
            finally:
                if pending_write is not None:
                    if write_stalled:
                        cleanup_safe = False
                        logger.warning(
                            "Temporary file write stalled for source file %s; "
                            "leaving temp file %s and its open descriptor for operator cleanup",
                            stored.id,
                            temp_path,
                        )
                    elif not await _wait_for_write_future(pending_write):
                        cleanup_safe = False
                        logger.warning(
                            "Timed out waiting for temporary file write for source file %s; "
                            "leaving temp file %s and its open descriptor for operator cleanup",
                            stored.id,
                            temp_path,
                        )
                    pending_write = None
                if cleanup_safe:
                    close_error: OSError | None = None
                    try:
                        target.close()
                    except OSError as exc:
                        close_error = exc
                    if close_error is not None and body_error is None:
                        raise close_error

            if written != size_bytes or hasher.hexdigest() != sha256:
                raise TerminalExtractionError(
                    "SOURCE_FILE_CORRUPTED",
                    f"stored object for source file {stored.id} failed integrity verification",
                )

            success = True
            return (
                StoredPdfInput(
                    path=temp_path,
                    size_bytes=size_bytes,
                    sha256=sha256,
                    mime_type=mime_type,
                    filename=stored.original_filename,
                ),
                temp_path,
            )
        except OSError as exc:
            # Temp-dir failures (including ENOSPC/EDQUOT) are terminal
            # configuration errors: retrying with the same filesystem layout is
            # not expected to recover, and leaving the item PENDING would hide
            # the misconfiguration behind silent retries.
            raise TerminalExtractionError(
                "STORAGE_CONFIGURATION_ERROR",
                f"temporary file error for source file {stored.id}: {type(exc).__name__}",
            ) from exc
        finally:
            if not success and temp_path is not None and cleanup_safe:
                # Sync unlink: cleanup must not be cancellable or leave files.
                _unlink_temp_file(temp_path)

    async def _persist_failure(
        self,
        source: _ExtractionSource,
        extractor: ContentExtractor[Any] | None,
        error: ExtractionError,
    ) -> None:
        async with self.session.begin():
            await self.extractions.create_failed(
                knowledge_item_id=source.knowledge_item_id,
                extractor_type=extractor.extractor_type if extractor is not None else None,
                extractor_version=extractor.version if extractor is not None else None,
                error_code=error.code,
                error_message=error.message,
            )
