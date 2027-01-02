import asyncio
import hashlib
import logging
import os
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fakes.pdf import make_encrypted_pdf, make_text_pdf
from fakes.storage import FakeObjectStorage
from memory_vault.content import normalize
from memory_vault.content.extraction import (
    ExtractionResult,
    ExtractionStatus,
    ExtractorType,
    RetryableExtractionError,
)
from memory_vault.content.extraction import pdf as pdf_module
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.models.user import User
from memory_vault.repositories.content_extractions import ContentExtractionRepository
from memory_vault.services import content_extraction as content_extraction_module
from memory_vault.services.content_extraction import (
    ContentExtractionOutcome,
    ContentExtractionService,
)
from memory_vault.services.outbox import PermanentOutboxError
from memory_vault.storage.errors import (
    StorageConfigurationError,
    StoragePermanentError,
    StorageTransientError,
)
from memory_vault.storage.keys import make_source_file_key
from memory_vault.storage.protocol import DEFAULT_CHUNK_SIZE

SessionFactory = async_sessionmaker[AsyncSession]

PDF_BYTES = make_text_pdf(["Hello Memory Vault"])
PDF_SHA256 = hashlib.sha256(PDF_BYTES).hexdigest()
BOM = b"\xef\xbb\xbf"


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


@dataclass(frozen=True, slots=True)
class _PdfCase:
    item_id: uuid.UUID
    source_file_id: uuid.UUID
    user_id: uuid.UUID
    storage_key: str


async def _cleanup(session_factory: SessionFactory, *, user_id: uuid.UUID) -> None:
    async with session_factory() as session:
        item_ids = list(
            (
                await session.scalars(
                    select(KnowledgeItem.id).where(KnowledgeItem.user_id == user_id)
                )
            ).all()
        )
        aggregate_ids = list(item_ids)
        if item_ids:
            extraction_ids = list(
                (
                    await session.scalars(
                        select(ContentExtraction.id).where(
                            ContentExtraction.knowledge_item_id.in_(item_ids)
                        )
                    )
                ).all()
            )
            chunk_set_ids = list(
                (
                    await session.scalars(
                        select(ContentChunkSet.id).where(
                            ContentChunkSet.knowledge_item_id.in_(item_ids)
                        )
                    )
                ).all()
            )
            aggregate_ids.extend(extraction_ids)
            aggregate_ids.extend(chunk_set_ids)
            if chunk_set_ids:
                embedding_set_ids = list(
                    (
                        await session.scalars(
                            select(ChunkEmbeddingSet.id).where(
                                ChunkEmbeddingSet.chunk_set_id.in_(chunk_set_ids)
                            )
                        )
                    ).all()
                )
                aggregate_ids.extend(embedding_set_ids)
        if aggregate_ids:
            await session.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
            )
        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()


async def _create_pdf_case(
    session_factory: SessionFactory,
    *,
    create_source_file: bool = True,
    source_status: SourceFileStatus = SourceFileStatus.STORED,
    actual_size_bytes: int | None = len(PDF_BYTES),
    sha256: str | None = PDF_SHA256,
    detected_mime_type: str | None = "application/pdf",
    original_filename: str | None = "Report.pdf",
    declared_mime_type: str | None = "application/pdf",
    declared_size_bytes: int | None = len(PDF_BYTES),
    error_code: str | None = None,
    error_message: str | None = None,
    storage_key: str | None = None,
) -> _PdfCase:
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Pdf")
        session.add(user)
        await session.flush()

        source_file_id = uuid.uuid4()
        key = storage_key or make_source_file_key(user.id, source_file_id)

        if create_source_file:
            source_file = SourceFile(
                id=source_file_id,
                user_id=user.id,
                telegram_update_id=_unique_telegram_id(),
                telegram_chat_id=_unique_telegram_id(),
                telegram_message_id=_unique_telegram_id(),
                telegram_file_id="telegram-file-id",
                telegram_file_unique_id=uuid.uuid4().hex[:32],
                original_filename=original_filename,
                declared_mime_type=declared_mime_type,
                declared_size_bytes=declared_size_bytes,
                detected_mime_type=detected_mime_type,
                actual_size_bytes=actual_size_bytes,
                sha256=sha256,
                storage_key=key,
                status=source_status,
                error_code=error_code,
                error_message=error_message,
            )
            session.add(source_file)

        content = f"source_file:{source_file_id}"
        item = KnowledgeItem(
            user_id=user.id,
            source_type=KnowledgeSourceType.PDF,
            source_id=source_file_id,
            title="PDF item",
            content=content,
            content_hash=normalize(content).content_hash,
            status=KnowledgeItemStatus.PENDING,
        )
        session.add(item)
        await session.commit()
        await session.refresh(item)

        return _PdfCase(
            item_id=item.id,
            source_file_id=source_file_id,
            user_id=user.id,
            storage_key=key,
        )


def _dir_entries(path: Path) -> list[Path]:
    return sorted(path.iterdir())


def _remove_temp_entries(path: Path) -> None:
    for entry in path.iterdir():
        entry.unlink(missing_ok=True)


def _open_fd_count() -> int:
    for directory in ("/dev/fd", "/proc/self/fd"):
        try:
            return len(os.listdir(directory))
        except OSError:
            continue
    raise AssertionError("cannot list open file descriptors")


async def _assert_fd_count_quiescent(
    baseline: int,
    *,
    timeout_seconds: float = 1.0,
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    while True:
        current = _open_fd_count()
        if current <= baseline:
            return
        if loop.time() >= deadline:
            assert current <= baseline, f"fd leak: {current} > {baseline}"
        await asyncio.sleep(0.01)


async def _rows_for_item(
    session_factory: SessionFactory,
    *,
    item_id: uuid.UUID,
) -> list[ContentExtraction]:
    async with session_factory() as session:
        result = await session.scalars(
            select(ContentExtraction).where(ContentExtraction.knowledge_item_id == item_id)
        )
        return list(result.all())


async def _item_snapshot(
    session_factory: SessionFactory,
    *,
    item_id: uuid.UUID,
) -> tuple[str, str, KnowledgeItemStatus, str | None]:
    async with session_factory() as session:
        item = await session.get(KnowledgeItem, item_id)
        assert item is not None
        return item.content, item.content_hash, item.status, item.title


async def _fetch_item(session_factory: SessionFactory, item_id: uuid.UUID) -> KnowledgeItem:
    async with session_factory() as session:
        item = await session.get(KnowledgeItem, item_id)
        assert item is not None
        return item


def _stored_storage(case: _PdfCase, data: bytes) -> FakeObjectStorage:
    storage = FakeObjectStorage()
    storage.seed(case.storage_key, data)
    return storage


async def _run(
    session_factory: SessionFactory,
    item_id: uuid.UUID,
    *,
    storage: FakeObjectStorage | None,
    temp_dir: Path,
) -> ContentExtractionOutcome:
    async with session_factory() as session:
        result = await ContentExtractionService(
            session,
            storage=storage,
            temp_dir=temp_dir,
        ).extract_for_item(item_id)
    return result.outcome


# --- success ---------------------------------------------------------------


async def test_stored_pdf_success_persists_success_row_and_leaves_item_untouched(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)

    try:
        before = await _item_snapshot(session_factory, item_id=case.item_id)

        outcome = await _run(
            session_factory,
            case.item_id,
            storage=storage,
            temp_dir=tmp_path,
        )

        assert outcome is ContentExtractionOutcome.PERSISTED

        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        row = rows[0]
        normalized = normalize("Hello Memory Vault")
        assert row.status is ExtractionStatus.SUCCESS
        assert row.extractor_type is ExtractorType.PDF
        assert row.extractor_version == 1
        assert row.content == normalized.content
        assert row.content_hash == normalized.content_hash
        assert row.title == "Report.pdf"
        assert row.extraction_metadata["page_count"] == 1
        assert row.error_code is None
        assert row.error_message is None
        assert row.empty_reason is None

        assert storage.open_calls == [case.storage_key]
        assert _dir_entries(tmp_path) == []
        assert await _item_snapshot(session_factory, item_id=case.item_id) == before
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_stored_pdf_streams_tiny_chunks(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = FakeObjectStorage(default_chunk_size=3)
    storage.seed(case.storage_key, PDF_BYTES)

    try:
        outcome = await _run(
            session_factory,
            case.item_id,
            storage=storage,
            temp_dir=tmp_path,
        )

        assert outcome is ContentExtractionOutcome.PERSISTED
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        assert rows[0].status is ExtractionStatus.SUCCESS
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_stored_pdf_with_bom_extracts_successfully(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    payload = BOM + PDF_BYTES
    case = await _create_pdf_case(
        session_factory,
        actual_size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    storage = _stored_storage(case, payload)

    try:
        outcome = await _run(
            session_factory,
            case.item_id,
            storage=storage,
            temp_dir=tmp_path,
        )

        assert outcome is ContentExtractionOutcome.PERSISTED
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert rows[0].status is ExtractionStatus.SUCCESS
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_terminal_already_exists_skips_storage_and_extraction(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory)

    async with session_factory() as session:
        repo = ContentExtractionRepository(session)
        await repo.create_terminal_if_absent(
            knowledge_item_id=case.item_id,
            extractor_type=ExtractorType.PDF,
            extractor_version=1,
            status=ExtractionStatus.SUCCESS,
            title="Existing",
            content="existing content",
            content_hash=normalize("existing content").content_hash,
            extraction_metadata={},
            empty_reason=None,
        )
        await session.commit()

    storage = FakeObjectStorage()
    try:
        outcome = await _run(
            session_factory,
            case.item_id,
            storage=storage,
            temp_dir=tmp_path,
        )

        assert outcome is ContentExtractionOutcome.ALREADY_EXISTS
        assert storage.calls == []
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        assert rows[0].content == "existing content"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


# --- terminal preparation errors ------------------------------------------


async def test_missing_source_file_fails_terminally(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory, create_source_file=False)
    storage = FakeObjectStorage()

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "SOURCE_FILE_MISSING"
        assert storage.calls == []
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.extractor_type is ExtractorType.PDF
        assert row.extractor_version == 1
        assert row.error_code == "SOURCE_FILE_MISSING"
        assert row.content is None
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


@pytest.mark.parametrize("status", [SourceFileStatus.PENDING, SourceFileStatus.FAILED])
async def test_not_stored_source_file_fails_terminally(
    session_factory: SessionFactory,
    tmp_path: Path,
    status: SourceFileStatus,
) -> None:
    if status is SourceFileStatus.PENDING:
        case = await _create_pdf_case(
            session_factory,
            source_status=status,
            actual_size_bytes=None,
            sha256=None,
            detected_mime_type=None,
        )
    else:
        case = await _create_pdf_case(
            session_factory,
            source_status=status,
            actual_size_bytes=None,
            sha256=None,
            detected_mime_type=None,
            error_code="SOURCE_FILE_TOO_LARGE",
            error_message="too big",
        )
    storage = FakeObjectStorage()

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "SOURCE_FILE_NOT_STORED"
        assert storage.calls == []
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.extractor_type is ExtractorType.PDF
        assert row.extractor_version == 1
        assert row.error_code == "SOURCE_FILE_NOT_STORED"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_stored_pdf_over_pdf_limit_fails_terminally(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    monkeypatch.setattr(content_extraction_module, "MAX_PDF_BYTES", len(PDF_BYTES) - 1)

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "PDF_TOO_LARGE"
        assert storage.calls == []
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert rows[0].error_code == "PDF_TOO_LARGE"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_missing_storage_configuration_fails_terminally(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory)

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=None,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "STORAGE_CONFIGURATION_ERROR"
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert rows[0].error_code == "STORAGE_CONFIGURATION_ERROR"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_missing_storage_object_fails_terminally(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = FakeObjectStorage()

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "SOURCE_OBJECT_MISSING"
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert rows[0].error_code == "SOURCE_OBJECT_MISSING"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


@pytest.mark.parametrize("corruption", ["short", "long", "checksum"])
async def test_corrupted_stored_object_fails_terminally(
    session_factory: SessionFactory,
    tmp_path: Path,
    corruption: str,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = FakeObjectStorage()
    if corruption == "short":
        storage.seed(case.storage_key, PDF_BYTES[:-1])
    elif corruption == "long":
        storage.seed(case.storage_key, PDF_BYTES + b"extra")
    else:
        storage.seed(case.storage_key, b"%PDF-1.4" + b"X" * (len(PDF_BYTES) - 8))

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "SOURCE_FILE_CORRUPTED"
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        assert rows[0].status is ExtractionStatus.FAILED
        assert rows[0].extractor_type is ExtractorType.PDF
        assert rows[0].extractor_version == 1
        assert rows[0].error_code == "SOURCE_FILE_CORRUPTED"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


@pytest.mark.parametrize("operation", ["open_stream", "iter_chunks"])
async def test_storage_transient_error_is_retryable(
    session_factory: SessionFactory,
    tmp_path: Path,
    operation: str,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    storage.inject_failure(operation, StorageTransientError("try later"))

    try:
        with pytest.raises(RetryableExtractionError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert not isinstance(exc_info.value, PermanentOutboxError)
        assert exc_info.value.code == "STORAGE_TRANSIENT"
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.extractor_type is ExtractorType.PDF
        assert row.extractor_version == 1
        assert row.error_code == "STORAGE_TRANSIENT"
        assert row.content is None
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_storage_permanent_error_is_terminal(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    storage.inject_failure("open_stream", StoragePermanentError("denied"))

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "STORAGE_PERMANENT"
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert rows[0].error_code == "STORAGE_PERMANENT"
        assert rows[0].extractor_type is ExtractorType.PDF
        assert rows[0].extractor_version == 1
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


# --- PDF parse errors persist terminal failures ----------------------------


@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        (b"not a pdf", "PDF_SIGNATURE_INVALID"),
        (b"%PDF-1.4\nthis is not a pdf at all\n", "CORRUPTED_PDF"),
        (make_encrypted_pdf("secret"), "ENCRYPTED_PDF"),
    ],
)
async def test_pdf_parse_errors_are_persisted_as_terminal_failures(
    session_factory: SessionFactory,
    tmp_path: Path,
    payload: bytes,
    expected_code: str,
) -> None:
    case = await _create_pdf_case(
        session_factory,
        actual_size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    storage = _stored_storage(case, payload)
    before = await _item_snapshot(session_factory, item_id=case.item_id)

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == expected_code
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.extractor_type is ExtractorType.PDF
        assert row.extractor_version == 1
        assert row.error_code == expected_code
        assert row.content is None
        assert row.content_hash is None
        assert _dir_entries(tmp_path) == []
        assert await _item_snapshot(session_factory, item_id=case.item_id) == before
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_storage_configuration_error_is_terminal_with_dedicated_code(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    storage.inject_failure(
        "open_stream",
        StorageConfigurationError("get_object failed: NoSuchBucket (HTTP 404)"),
    )

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "STORAGE_CONFIGURATION_ERROR"
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        assert rows[0].status is ExtractionStatus.FAILED
        assert rows[0].extractor_type is ExtractorType.PDF
        assert rows[0].extractor_version == 1
        assert rows[0].error_code == "STORAGE_CONFIGURATION_ERROR"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_temp_file_creation_oserror_is_configuration_error(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)

    def failing_mkstemp(*args: Any, **kwargs: Any) -> Any:
        raise OSError("No space left on device")

    monkeypatch.setattr(content_extraction_module.tempfile, "mkstemp", failing_mkstemp)

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "STORAGE_CONFIGURATION_ERROR"
        assert storage.open_calls == []
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert rows[0].error_code == "STORAGE_CONFIGURATION_ERROR"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_temp_file_write_oserror_is_configuration_error(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    real_open = content_extraction_module._open_temp_file
    targets: list[Any] = []

    class _FailingTarget:
        def __init__(self, real: Any) -> None:
            self._real = real
            self.closed = False

        def write(self, data: bytes) -> None:
            raise OSError("disk full")

        def close(self) -> None:
            self.closed = True
            self._real.close()

    def fake_open(fd: int) -> Any:
        target = _FailingTarget(real_open(fd))
        targets.append(target)
        return target

    monkeypatch.setattr(content_extraction_module, "_open_temp_file", fake_open)

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "STORAGE_CONFIGURATION_ERROR"
        assert storage.open_calls == [case.storage_key]
        assert len(targets) == 1
        assert targets[0].closed is True
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert rows[0].error_code == "STORAGE_CONFIGURATION_ERROR"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_extraction_offloads_chunk_writes_and_keeps_short_syscalls_sync(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    main_thread = threading.get_ident()
    records: dict[str, list[int]] = {
        "mkstemp": [],
        "open": [],
        "write": [],
        "close": [],
        "unlink": [],
    }

    real_mkstemp = content_extraction_module.tempfile.mkstemp
    real_open = content_extraction_module._open_temp_file
    real_unlink = content_extraction_module._unlink_temp_file

    def recording_mkstemp(*args: Any, **kwargs: Any) -> Any:
        records["mkstemp"].append(threading.get_ident())
        return real_mkstemp(*args, **kwargs)

    class _RecordingTarget:
        def __init__(self, real: Any) -> None:
            self._real = real

        def write(self, data: bytes) -> Any:
            records["write"].append(threading.get_ident())
            return self._real.write(data)

        def close(self) -> None:
            records["close"].append(threading.get_ident())
            self._real.close()

    def recording_open(fd: int) -> Any:
        records["open"].append(threading.get_ident())
        return _RecordingTarget(real_open(fd))

    def recording_unlink(path: Path) -> None:
        records["unlink"].append(threading.get_ident())
        real_unlink(path)

    monkeypatch.setattr(
        content_extraction_module.tempfile,
        "mkstemp",
        recording_mkstemp,
    )
    monkeypatch.setattr(content_extraction_module, "_open_temp_file", recording_open)
    monkeypatch.setattr(content_extraction_module, "_unlink_temp_file", recording_unlink)

    try:
        outcome = await _run(
            session_factory,
            case.item_id,
            storage=storage,
            temp_dir=tmp_path,
        )

        assert outcome is ContentExtractionOutcome.PERSISTED
        assert records["mkstemp"] == [main_thread]
        assert records["open"] == [main_thread]
        assert records["close"] == [main_thread]
        assert records["unlink"] == [main_thread]
        assert records["write"]
        assert all(ident != main_thread for ident in records["write"])
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


class _BlockingStreamStorage(FakeObjectStorage):
    def __init__(self) -> None:
        super().__init__()
        self.stream_started = asyncio.Event()
        self.release = asyncio.Event()

    def open_stream(
        self,
        key: str,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Any:
        base_reader = super().open_stream(key, chunk_size=chunk_size)
        storage = self

        class _BlockingReader:
            def __init__(self) -> None:
                self._inner: Any = None

            async def __aenter__(self) -> Any:
                self._inner = await base_reader.__aenter__()
                return self

            async def __aexit__(self, *args: Any) -> None:
                await base_reader.__aexit__(*args)

            async def iter_chunks(self, *, chunk_size: int | None = None) -> Any:
                storage.stream_started.set()
                await storage.release.wait()
                async for chunk in self._inner.iter_chunks(chunk_size=chunk_size):
                    yield chunk

        return _BlockingReader()


async def test_extraction_cancelled_before_write_thread_starts(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _BlockingStreamStorage()
    storage.seed(case.storage_key, PDF_BYTES)
    baseline = _open_fd_count()

    try:
        task = asyncio.create_task(
            _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )
        )
        await asyncio.wait_for(storage.stream_started.wait(), timeout=2)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert _dir_entries(tmp_path) == []
        assert await _rows_for_item(session_factory, item_id=case.item_id) == []
        await _assert_fd_count_quiescent(baseline)
    finally:
        storage.release.set()
        await _cleanup(session_factory, user_id=case.user_id)


async def test_extraction_cancelled_while_write_thread_running_waits_before_close(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    real_open = content_extraction_module._open_temp_file
    targets: list[Any] = []

    class _BlockingTarget:
        def __init__(self, real: Any) -> None:
            self._real = real
            self.started = threading.Event()
            self.release = threading.Event()
            self.closed = False

        def write(self, data: bytes) -> Any:
            self.started.set()
            self.release.wait(timeout=5)
            return self._real.write(data)

        def close(self) -> None:
            self.closed = True
            self._real.close()

    def fake_open(fd: int) -> Any:
        target = _BlockingTarget(real_open(fd))
        targets.append(target)
        return target

    monkeypatch.setattr(content_extraction_module, "_open_temp_file", fake_open)
    baseline = _open_fd_count()
    task = asyncio.create_task(
        _run(
            session_factory,
            case.item_id,
            storage=storage,
            temp_dir=tmp_path,
        )
    )

    try:
        for _ in range(400):
            if targets and targets[0].started.is_set():
                break
            await asyncio.sleep(0.005)
        assert targets and targets[0].started.is_set()

        task.cancel()
        await asyncio.sleep(0.02)
        # Cleanup waits for the in-flight executor write before closing.
        assert not task.done()

        targets[0].release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert targets[0].closed is True
        assert _dir_entries(tmp_path) == []
        assert await _rows_for_item(session_factory, item_id=case.item_id) == []
        await _assert_fd_count_quiescent(baseline)
    finally:
        if targets:
            targets[0].release.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await _cleanup(session_factory, user_id=case.user_id)


async def test_extraction_cancelled_after_write_thread_finished_cleans_temp(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    extraction_started = asyncio.Event()

    async def blocking_extract(self: Any, source: Any) -> Any:
        extraction_started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(pdf_module.PdfExtractor, "extract", blocking_extract)
    baseline = _open_fd_count()
    task = asyncio.create_task(
        _run(
            session_factory,
            case.item_id,
            storage=storage,
            temp_dir=tmp_path,
        )
    )

    try:
        await asyncio.wait_for(extraction_started.wait(), timeout=2)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert _dir_entries(tmp_path) == []
        assert await _rows_for_item(session_factory, item_id=case.item_id) == []
        await _assert_fd_count_quiescent(baseline)
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await _cleanup(session_factory, user_id=case.user_id)


async def test_source_file_belonging_to_another_user_is_treated_as_missing(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    other_case = await _create_pdf_case(session_factory)
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Other")
        session.add(user)
        await session.flush()
        content = f"source_file:{other_case.source_file_id}"
        item = KnowledgeItem(
            user_id=user.id,
            source_type=KnowledgeSourceType.PDF,
            source_id=other_case.source_file_id,
            title="PDF item",
            content=content,
            content_hash=normalize(content).content_hash,
            status=KnowledgeItemStatus.PENDING,
        )
        session.add(item)
        await session.commit()
        await session.refresh(item)
        item_id = item.id
        user_id = user.id

    storage = _stored_storage(other_case, PDF_BYTES)
    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _run(
                session_factory,
                item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "SOURCE_FILE_MISSING"
        assert storage.calls == []
        rows = await _rows_for_item(session_factory, item_id=item_id)
        assert len(rows) == 1
        assert rows[0].error_code == "SOURCE_FILE_MISSING"
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)
        await _cleanup(session_factory, user_id=other_case.user_id)


async def test_pdf_io_error_is_persisted_as_retryable_failure(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)

    def failing_open_reader(stream: object) -> object:
        raise OSError("temporary file unreadable")

    monkeypatch.setattr(
        pdf_module.PdfExtractor,
        "_open_reader",
        staticmethod(failing_open_reader),
    )

    try:
        with pytest.raises(RetryableExtractionError) as exc_info:
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        assert exc_info.value.code == "PDF_IO_ERROR"
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.extractor_type is ExtractorType.PDF
        assert row.extractor_version == 1
        assert row.error_code == "PDF_IO_ERROR"
        assert row.content is None
        assert row.content_hash is None
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_cancellation_propagates_without_persisting_row_and_cleans_temp(
    session_factory: SessionFactory,
    tmp_path: Path,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    storage.inject_failure("iter_chunks", asyncio.CancelledError())

    try:
        with pytest.raises(asyncio.CancelledError):
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert rows == []
        assert _dir_entries(tmp_path) == []
        item = await _fetch_item(session_factory, case.item_id)
        assert item.status is KnowledgeItemStatus.PENDING
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_pdf_unexpected_exception_persists_no_row(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)

    async def boom(
        self: pdf_module.PdfExtractor,
        source: Any,
    ) -> ExtractionResult:
        raise RuntimeError("pdf exploded")

    monkeypatch.setattr(pdf_module.PdfExtractor, "extract", boom)

    try:
        with pytest.raises(RuntimeError, match="pdf exploded"):
            await _run(
                session_factory,
                case.item_id,
                storage=storage,
                temp_dir=tmp_path,
            )

        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert rows == []
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=case.user_id)


async def test_extraction_write_timeout_returns_retryable_and_leaves_temp_file(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        content_extraction_module,
        "TEMP_WRITE_JOIN_TIMEOUT_SECONDS",
        0.1,
    )
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    real_open = content_extraction_module._open_temp_file
    targets: list[Any] = []

    class _StuckTarget:
        def __init__(self, real: Any) -> None:
            self._real = real
            self.started = threading.Event()
            self.release = threading.Event()
            self.closed = False

        def write(self, data: bytes) -> Any:
            self.started.set()
            self.release.wait(timeout=5)
            return self._real.write(data)

        def close(self) -> None:
            self.closed = True
            self._real.close()

    def fake_open(fd: int) -> Any:
        target = _StuckTarget(real_open(fd))
        targets.append(target)
        return target

    monkeypatch.setattr(content_extraction_module, "_open_temp_file", fake_open)
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(
        _run(
            session_factory,
            case.item_id,
            storage=storage,
            temp_dir=tmp_path,
        )
    )

    try:
        for _ in range(400):
            if targets and targets[0].started.is_set():
                break
            await asyncio.sleep(0.005)
        assert targets and targets[0].started.is_set()
        started_at = loop.time()

        with caplog.at_level(logging.WARNING, logger=content_extraction_module.__name__):
            with pytest.raises(RetryableExtractionError) as exc_info:
                await asyncio.wait_for(task, timeout=1.5)
        elapsed = loop.time() - started_at

        assert exc_info.value.code == "TEMP_FILE_WRITE_TIMEOUT"
        assert elapsed < 1.0
        assert targets[0].closed is False
        assert len(_dir_entries(tmp_path)) == 1
        rows = await _rows_for_item(session_factory, item_id=case.item_id)
        assert len(rows) == 1
        assert rows[0].status is ExtractionStatus.FAILED
        assert rows[0].error_code == "TEMP_FILE_WRITE_TIMEOUT"
        warnings = [record.getMessage() for record in caplog.records]
        assert any("leaving temp file" in message for message in warnings)
    finally:
        if targets:
            targets[0].release.set()
        await asyncio.sleep(0.05)
        if targets and not targets[0].closed:
            targets[0].close()
        _remove_temp_entries(tmp_path)
        await _cleanup(session_factory, user_id=case.user_id)


async def test_extraction_cancellation_with_stuck_write_finishes_bounded(
    session_factory: SessionFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        content_extraction_module,
        "TEMP_WRITE_JOIN_TIMEOUT_SECONDS",
        0.1,
    )
    case = await _create_pdf_case(session_factory)
    storage = _stored_storage(case, PDF_BYTES)
    real_open = content_extraction_module._open_temp_file
    targets: list[Any] = []

    class _StuckTarget:
        def __init__(self, real: Any) -> None:
            self._real = real
            self.started = threading.Event()
            self.release = threading.Event()
            self.closed = False

        def write(self, data: bytes) -> Any:
            self.started.set()
            self.release.wait(timeout=5)
            return self._real.write(data)

        def close(self) -> None:
            self.closed = True
            self._real.close()

    def fake_open(fd: int) -> Any:
        target = _StuckTarget(real_open(fd))
        targets.append(target)
        return target

    monkeypatch.setattr(content_extraction_module, "_open_temp_file", fake_open)
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(
        _run(
            session_factory,
            case.item_id,
            storage=storage,
            temp_dir=tmp_path,
        )
    )

    try:
        for _ in range(400):
            if targets and targets[0].started.is_set():
                break
            await asyncio.sleep(0.005)
        assert targets and targets[0].started.is_set()
        task.cancel()
        started_at = loop.time()

        with caplog.at_level(logging.WARNING, logger=content_extraction_module.__name__):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1.5)
        elapsed = loop.time() - started_at

        assert elapsed < 1.0
        assert targets[0].closed is False
        assert len(_dir_entries(tmp_path)) == 1
        assert await _rows_for_item(session_factory, item_id=case.item_id) == []
        warnings = [record.getMessage() for record in caplog.records]
        assert any("leaving temp file" in message for message in warnings)
    finally:
        if targets:
            targets[0].release.set()
        await asyncio.sleep(0.05)
        if targets and not targets[0].closed:
            targets[0].close()
        _remove_temp_entries(tmp_path)
        await _cleanup(session_factory, user_id=case.user_id)
