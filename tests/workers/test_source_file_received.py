import asyncio
import hashlib
import logging
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from fakes.pdf import make_text_pdf
from fakes.storage import FakeObjectStorage
from fakes.telegram import FakeTelegramFileDownloader
from memory_vault.bot.file_downloader import AiogramFileDownloader
from memory_vault.content import normalize
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.models.user import User
from memory_vault.repositories.source_files import SourceFileRepository
from memory_vault.schemas.source_files import TelegramDocumentCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.content_extraction import EXTRACTION_REQUESTED_EVENT_TYPE
from memory_vault.services.outbox import OutboxService, PermanentOutboxError
from memory_vault.services.source_files import (
    SOURCE_FILE_AGGREGATE_TYPE,
    SOURCE_FILE_RECEIVED_EVENT_TYPE,
    SourceFileService,
)
from memory_vault.services.telegram_download import (
    TelegramFilePermanentError,
    TelegramFileTransientError,
)
from memory_vault.storage.errors import (
    StorageConfigurationError,
    StoragePermanentError,
    StorageTransientError,
)
from memory_vault.workers import source_file_received as worker_module
from memory_vault.workers.outbox_worker import OutboxWorker
from memory_vault.workers.source_file_received import (
    PROCESSING_ABANDONED,
    SOURCE_FILE_BACKPRESSURE,
    SOURCE_FILE_MEMORY,
    SOURCE_FILE_SIGNATURE_INVALID,
    SOURCE_FILE_SIZE_INVALID,
    SOURCE_FILE_TOO_LARGE,
    SOURCE_FILE_WRITER_TIMEOUT,
    STORAGE_CONFIGURATION_ERROR,
    STORAGE_PERMANENT,
    UNSUPPORTED_MIME_TYPE,
    SourceFileBackpressureError,
    SourceFileWriterTimeoutError,
    create_source_file_received_handler,
)

SessionFactory = async_sessionmaker[AsyncSession]

MAX_OBJECT_BYTES = 20 * 1024 * 1024
PDF_BYTES = make_text_pdf(["Hello Memory Vault"])
PDF_SHA256 = hashlib.sha256(PDF_BYTES).hexdigest()
BOM = b"\xef\xbb\xbf"


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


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


def _document_data(**overrides: Any) -> TelegramDocumentCreate:
    values: dict[str, Any] = {
        "telegram_update_id": _unique_telegram_id(),
        "telegram_chat_id": _unique_telegram_id(),
        "telegram_message_id": _unique_telegram_id(),
        "file_id": "telegram-file-id",
        "file_unique_id": uuid.uuid4().hex[:32],
        "original_filename": "Report.pdf",
        "declared_mime_type": "application/pdf",
        "declared_size_bytes": len(PDF_BYTES),
        "user": TelegramUserCreate(
            telegram_user_id=_unique_telegram_id(),
            first_name="Alice",
        ),
    }
    values.update(overrides)
    return TelegramDocumentCreate(**values)


class SourceFileHarness:
    def __init__(self, session_factory: SessionFactory) -> None:
        self.session_factory = session_factory
        self.user_ids: list[uuid.UUID] = []
        self.event_ids: list[uuid.UUID] = []

    async def register_document(self, **overrides: Any) -> tuple[SourceFile, OutboxEvent]:
        data = _document_data(**overrides)
        async with self.session_factory() as session:
            source_file = await SourceFileService(session).register_incoming_document(data)
        assert source_file is not None
        self.user_ids.append(source_file.user_id)
        event = await self.get_event_for_aggregate(source_file.id)
        assert event is not None
        self.event_ids.append(event.id)
        return source_file, event

    async def create_event(
        self,
        source_file_id: uuid.UUID,
        *,
        event_type: str = SOURCE_FILE_RECEIVED_EVENT_TYPE,
        payload: dict[str, Any] | None = None,
    ) -> OutboxEvent:
        if payload is None:
            payload = {"source_file_id": str(source_file_id)}
        async with self.session_factory() as session:
            event = await OutboxService(session).create_event(
                event_type=event_type,
                aggregate_type=SOURCE_FILE_AGGREGATE_TYPE,
                aggregate_id=source_file_id,
                payload=payload,
            )
        self.event_ids.append(event.id)
        return event

    async def create_raw_event(self, *, aggregate_id: uuid.UUID, payload: Any) -> OutboxEvent:
        async with self.session_factory() as session:
            event = OutboxEvent(
                event_type=SOURCE_FILE_RECEIVED_EVENT_TYPE,
                aggregate_type=SOURCE_FILE_AGGREGATE_TYPE,
                aggregate_id=aggregate_id,
                payload=payload,
            )
            session.add(event)
            await session.commit()
        self.event_ids.append(event.id)
        return event

    async def get_event_for_aggregate(self, aggregate_id: uuid.UUID) -> OutboxEvent | None:
        async with self.session_factory() as session:
            return await session.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == SOURCE_FILE_RECEIVED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == aggregate_id,
                )
            )

    async def get_event(self, event_id: uuid.UUID) -> OutboxEvent | None:
        async with self.session_factory() as session:
            return await session.get(OutboxEvent, event_id)

    async def get_source_file(self, source_file_id: uuid.UUID) -> SourceFile | None:
        async with self.session_factory() as session:
            return await session.get(SourceFile, source_file_id)

    async def items_for_source(self, source_file_id: uuid.UUID) -> list[KnowledgeItem]:
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(KnowledgeItem).where(
                    KnowledgeItem.source_type == KnowledgeSourceType.PDF,
                    KnowledgeItem.source_id == source_file_id,
                )
            )
            return list(rows.all())

    async def extraction_events_for(self, item_id: uuid.UUID) -> list[OutboxEvent]:
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == EXTRACTION_REQUESTED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == item_id,
                )
            )
            return list(rows.all())

    async def extractions_for(self, item_id: uuid.UUID) -> list[ContentExtraction]:
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(ContentExtraction).where(ContentExtraction.knowledge_item_id == item_id)
            )
            return list(rows.all())

    async def mark_stored(self, source_file_id: uuid.UUID) -> None:
        async with self.session_factory() as session:
            await SourceFileRepository(session).mark_stored(
                source_file_id,
                detected_mime_type="application/pdf",
                actual_size_bytes=len(PDF_BYTES),
                sha256=PDF_SHA256,
            )
            await session.commit()

    async def mark_failed(
        self,
        source_file_id: uuid.UUID,
        *,
        code: str = PROCESSING_ABANDONED,
        message: str = "abandoned",
    ) -> None:
        async with self.session_factory() as session:
            await SourceFileRepository(session).mark_failed(
                source_file_id,
                error_code=code,
                error_message=message,
            )
            await session.commit()

    async def make_available(self, event_id: uuid.UUID) -> None:
        async with self.session_factory() as session:
            await session.execute(
                update(OutboxEvent)
                .where(OutboxEvent.id == event_id)
                .values(available_at=func.now())
            )
            await session.commit()

    async def cleanup(self) -> None:
        async with self.session_factory() as session:
            item_ids: list[uuid.UUID] = []
            source_file_ids: list[uuid.UUID] = []
            if self.user_ids:
                item_ids = list(
                    (
                        await session.scalars(
                            select(KnowledgeItem.id).where(KnowledgeItem.user_id.in_(self.user_ids))
                        )
                    ).all()
                )
                source_file_ids = list(
                    (
                        await session.scalars(
                            select(SourceFile.id).where(SourceFile.user_id.in_(self.user_ids))
                        )
                    ).all()
                )

            extraction_ids: list[uuid.UUID] = []
            chunk_set_ids: list[uuid.UUID] = []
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
                await session.execute(
                    delete(ContentExtraction).where(
                        ContentExtraction.knowledge_item_id.in_(item_ids)
                    )
                )

            embedding_set_ids: list[uuid.UUID] = []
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
            aggregate_ids = [
                *item_ids,
                *source_file_ids,
                *extraction_ids,
                *chunk_set_ids,
                *embedding_set_ids,
            ]
            conditions = []
            if aggregate_ids:
                conditions.append(OutboxEvent.aggregate_id.in_(aggregate_ids))
            if self.event_ids:
                conditions.append(OutboxEvent.id.in_(self.event_ids))
            if conditions:
                await session.execute(delete(OutboxEvent).where(or_(*conditions)))

            if item_ids:
                await session.execute(delete(KnowledgeItem).where(KnowledgeItem.id.in_(item_ids)))
            if self.user_ids:
                await session.execute(
                    delete(SourceFile).where(SourceFile.user_id.in_(self.user_ids))
                )
                await session.execute(delete(User).where(User.id.in_(self.user_ids)))

            await session.commit()


@pytest_asyncio.fixture
async def source_files(engine: AsyncEngine) -> AsyncIterator[SourceFileHarness]:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    harness = SourceFileHarness(session_factory)
    try:
        yield harness
    finally:
        await harness.cleanup()


def _handler(
    harness: SourceFileHarness,
    *,
    storage: FakeObjectStorage | None = None,
    downloader: FakeTelegramFileDownloader | None = None,
    max_object_bytes: int = MAX_OBJECT_BYTES,
    temp_dir: Any = None,
) -> Any:
    return create_source_file_received_handler(
        harness.session_factory,
        storage=storage if storage is not None else FakeObjectStorage(),
        downloader=(
            downloader if downloader is not None else FakeTelegramFileDownloader(payload=PDF_BYTES)
        ),
        max_object_bytes=max_object_bytes,
        temp_dir=temp_dir,
    )


def _worker(
    harness: SourceFileHarness,
    handler: Any,
    *,
    max_attempts: int = 3,
) -> OutboxWorker:
    return OutboxWorker(
        harness.session_factory,
        handlers={SOURCE_FILE_RECEIVED_EVENT_TYPE: handler},
        worker_id="source-file-worker",
        batch_size=1,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=max_attempts,
        poll_interval=1.0,
    )


async def _expect_terminal(
    harness: SourceFileHarness,
    handler: Any,
    event: OutboxEvent,
    source_file_id: uuid.UUID,
    expected_code: str,
) -> SourceFile:
    with pytest.raises(PermanentOutboxError) as exc_info:
        await handler(event)

    assert exc_info.value.code == expected_code

    stored = await harness.get_source_file(source_file_id)
    assert stored is not None
    assert stored.status is SourceFileStatus.FAILED
    assert stored.error_code == expected_code
    assert stored.error_message is not None
    return stored


# --- success paths -------------------------------------------------------


async def test_worker_stores_source_file_and_creates_item_and_event(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document(
        original_filename="Report.pdf",
    )
    storage = FakeObjectStorage()
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    worker = _worker(
        source_files,
        _handler(source_files, storage=storage, downloader=downloader, temp_dir=tmp_path),
    )

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert processed == 1

    stored_event = await source_files.get_event(event.id)
    assert stored_event is not None
    assert stored_event.status == OutboxEventStatus.PROCESSED
    assert stored_event.processed_at is not None
    assert stored_event.last_error is None

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED
    assert stored.detected_mime_type == "application/pdf"
    assert stored.actual_size_bytes == len(PDF_BYTES)
    assert stored.sha256 == PDF_SHA256
    assert stored.error_code is None
    assert stored.error_message is None
    assert stored.storage_key == source_file.storage_key

    assert downloader.file_ids == [source_file.telegram_file_id]
    assert storage.put_calls == [(source_file.storage_key, "application/pdf", len(PDF_BYTES))]
    object_ = storage.objects[source_file.storage_key]
    assert object_.data == PDF_BYTES
    assert object_.content_type == "application/pdf"

    items = await source_files.items_for_source(source_file.id)
    assert len(items) == 1
    item = items[0]
    expected_content = f"source_file:{source_file.id}"
    assert item.user_id == source_file.user_id
    assert item.source_type is KnowledgeSourceType.PDF
    assert item.source_id == source_file.id
    assert item.content == expected_content
    assert item.content_hash == normalize(expected_content).content_hash
    assert item.title == "Report.pdf"
    assert item.status is KnowledgeItemStatus.PENDING

    extraction_events = await source_files.extraction_events_for(item.id)
    assert len(extraction_events) == 1
    extraction_event = extraction_events[0]
    assert extraction_event.aggregate_type == "knowledge_item"
    assert extraction_event.aggregate_id == item.id
    assert extraction_event.payload == {"knowledge_item_id": str(item.id)}
    assert extraction_event.status == OutboxEventStatus.PENDING
    assert list(tmp_path.iterdir()) == []


async def test_worker_handles_tiny_download_chunks(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES, chunk_size=3)
    storage = FakeObjectStorage(default_chunk_size=5)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )

    await handler(event)

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED
    assert stored.sha256 == PDF_SHA256
    assert stored.actual_size_bytes == len(PDF_BYTES)
    assert storage.objects[source_file.storage_key].data == PDF_BYTES
    assert list(tmp_path.iterdir()) == []


async def test_worker_accepts_single_utf8_bom_before_signature(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    payload = BOM + PDF_BYTES
    source_file, event = await source_files.register_document(declared_size_bytes=len(payload))
    storage = FakeObjectStorage()
    handler = _handler(
        source_files,
        storage=storage,
        downloader=FakeTelegramFileDownloader(payload=payload),
        temp_dir=tmp_path,
    )

    await handler(event)

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED
    assert stored.sha256 == hashlib.sha256(payload).hexdigest()
    assert storage.objects[source_file.storage_key].data == payload
    assert list(tmp_path.iterdir()) == []


async def test_worker_creates_temp_file_in_configured_directory_during_download(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()
    seen_temp_files: list[int] = []

    def on_download(file_id: str, destination: Any) -> None:
        seen_temp_files.append(len(list(tmp_path.iterdir())))

    downloader = FakeTelegramFileDownloader(
        payload=PDF_BYTES,
        on_download=on_download,
    )
    handler = _handler(
        source_files,
        storage=FakeObjectStorage(),
        downloader=downloader,
        temp_dir=tmp_path,
    )

    await handler(event)

    assert seen_temp_files == [1]
    assert list(tmp_path.iterdir()) == []


# --- terminal validation failures ---------------------------------------


async def test_declared_size_too_large_fails_terminally_and_worker_marks_event_failed(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document(
        declared_size_bytes=MAX_OBJECT_BYTES + 1
    )
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    storage = FakeObjectStorage()
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )
    worker = _worker(source_files, handler, max_attempts=3)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert processed == 1

    stored_event = await source_files.get_event(event.id)
    assert stored_event is not None
    assert stored_event.status == OutboxEventStatus.FAILED
    assert stored_event.attempt_count == 1
    assert stored_event.last_error is not None
    assert SOURCE_FILE_TOO_LARGE in stored_event.last_error
    assert stored_event.locked_by is None
    assert stored_event.lease_token is None
    assert stored_event.lease_expires_at is None

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.FAILED
    assert stored.error_code == SOURCE_FILE_TOO_LARGE
    assert downloader.file_ids == []
    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []


async def test_declared_size_zero_fails_terminally_before_download(
    source_files: SourceFileHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file_id = uuid.uuid4()
    event = await source_files.create_event(source_file_id)

    async def fake_snapshot(session_factory: Any, requested_id: uuid.UUID) -> Any:
        assert requested_id == source_file_id
        return worker_module._SourceFileSnapshot(
            id=source_file_id,
            status=SourceFileStatus.PENDING,
            storage_key=f"source-files/{uuid.uuid4()}/{source_file_id}/original",
            telegram_file_id="telegram-file-id",
            original_filename=None,
            declared_mime_type=None,
            declared_size_bytes=0,
        )

    monkeypatch.setattr(worker_module, "_read_snapshot", fake_snapshot)
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    handler = _handler(source_files, downloader=downloader)

    with pytest.raises(PermanentOutboxError) as exc_info:
        await handler(event)

    assert exc_info.value.code == SOURCE_FILE_SIZE_INVALID
    assert downloader.file_ids == []


async def test_unsupported_declared_mime_fails_terminally(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document(
        declared_mime_type="application/octet-stream"
    )
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    storage = FakeObjectStorage()
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        UNSUPPORTED_MIME_TYPE,
    )

    assert downloader.file_ids == []
    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []


async def test_empty_download_fails_with_size_invalid(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document(declared_size_bytes=None)
    storage = FakeObjectStorage()
    handler = _handler(
        source_files,
        storage=storage,
        downloader=FakeTelegramFileDownloader(payload=b""),
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        SOURCE_FILE_SIZE_INVALID,
    )

    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("payload", "extra_code"),
    [
        (b"not a pdf at all", None),
        (BOM, None),
        (BOM + BOM + PDF_BYTES, None),
    ],
)
async def test_invalid_pdf_signature_fails_terminally(
    source_files: SourceFileHarness,
    tmp_path: Any,
    payload: bytes,
    extra_code: str | None,
) -> None:
    source_file, event = await source_files.register_document(
        declared_size_bytes=len(payload) or None
    )
    storage = FakeObjectStorage()
    handler = _handler(
        source_files,
        storage=storage,
        downloader=FakeTelegramFileDownloader(payload=payload),
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        SOURCE_FILE_SIGNATURE_INVALID,
    )

    assert extra_code is None
    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []


async def test_download_exceeding_max_object_bytes_fails_too_large(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document(declared_size_bytes=None)
    storage = FakeObjectStorage()
    handler = _handler(
        source_files,
        storage=storage,
        downloader=FakeTelegramFileDownloader(payload=PDF_BYTES),
        max_object_bytes=10,
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        SOURCE_FILE_TOO_LARGE,
    )

    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "error_code",
    ["TELEGRAM_FILE_TOO_LARGE", "TELEGRAM_FILE_UNAVAILABLE"],
)
async def test_telegram_permanent_errors_fail_terminally(
    source_files: SourceFileHarness,
    tmp_path: Any,
    error_code: str,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    downloader = FakeTelegramFileDownloader(
        error=TelegramFilePermanentError(error_code, "telegram said no")
    )
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )

    await _expect_terminal(source_files, handler, event, source_file.id, error_code)

    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []


# --- retryable failures --------------------------------------------------


async def test_transient_telegram_error_leaves_pending_and_is_retried_by_worker(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    downloader = FakeTelegramFileDownloader(
        payload=PDF_BYTES,
        error=TelegramFileTransientError("TELEGRAM_DOWNLOAD_FAILED", "later"),
    )
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )
    worker = _worker(source_files, handler, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    first = await source_files.get_event(event.id)
    assert first is not None
    assert first.status == OutboxEventStatus.PENDING
    assert first.attempt_count == 1
    assert first.last_error is not None
    assert "TELEGRAM_DOWNLOAD_FAILED" in first.last_error

    pending = await source_files.get_source_file(source_file.id)
    assert pending is not None
    assert pending.status is SourceFileStatus.PENDING
    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []

    downloader.error = None
    await source_files.make_available(event.id)
    await asyncio.wait_for(worker.run_once(), timeout=5)

    second = await source_files.get_event(event.id)
    assert second is not None
    assert second.status == OutboxEventStatus.PROCESSED
    assert second.last_error is None

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED
    assert list(tmp_path.iterdir()) == []


async def test_transient_storage_error_leaves_pending_and_raises(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    storage.inject_failure("put_stream", StorageTransientError("try later"))
    handler = _handler(
        source_files,
        storage=storage,
        downloader=FakeTelegramFileDownloader(payload=PDF_BYTES),
        temp_dir=tmp_path,
    )

    with pytest.raises(StorageTransientError):
        await handler(event)

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.PENDING
    assert stored.error_code is None
    assert list(tmp_path.iterdir()) == []


async def test_permanent_storage_error_fails_terminally(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    storage.inject_failure("put_stream", StoragePermanentError("denied"))
    handler = _handler(
        source_files,
        storage=storage,
        downloader=FakeTelegramFileDownloader(payload=PDF_BYTES),
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        STORAGE_PERMANENT,
    )

    assert storage.objects == {}
    assert list(tmp_path.iterdir()) == []


async def test_upload_then_database_failure_retries_and_overwrites_object(
    source_files: SourceFileHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )
    worker = _worker(source_files, handler, max_attempts=3)

    original_finalize = SourceFileService.finalize_stored
    calls = 0

    async def flaky_finalize(self: SourceFileService, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("database unavailable")
        return await original_finalize(self, *args, **kwargs)

    monkeypatch.setattr(SourceFileService, "finalize_stored", flaky_finalize)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    first_event = await source_files.get_event(event.id)
    assert first_event is not None
    assert first_event.status == OutboxEventStatus.PENDING
    assert first_event.attempt_count == 1
    assert first_event.last_error is not None
    assert "database unavailable" in first_event.last_error

    pending = await source_files.get_source_file(source_file.id)
    assert pending is not None
    assert pending.status is SourceFileStatus.PENDING
    assert storage.objects[source_file.storage_key].data == PDF_BYTES
    assert await source_files.items_for_source(source_file.id) == []
    assert list(tmp_path.iterdir()) == []

    await source_files.make_available(event.id)
    await asyncio.wait_for(worker.run_once(), timeout=5)

    second_event = await source_files.get_event(event.id)
    assert second_event is not None
    assert second_event.status == OutboxEventStatus.PROCESSED
    assert second_event.last_error is None

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED
    assert storage.objects[source_file.storage_key].data == PDF_BYTES
    assert storage.put_calls == [
        (source_file.storage_key, "application/pdf", len(PDF_BYTES)),
        (source_file.storage_key, "application/pdf", len(PDF_BYTES)),
    ]
    items = await source_files.items_for_source(source_file.id)
    assert len(items) == 1
    assert len(await source_files.extraction_events_for(items[0].id)) == 1
    assert list(tmp_path.iterdir()) == []


# --- cancellation and temp cleanup --------------------------------------


async def test_cancellation_propagates_and_removes_temp_file(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()

    async def cancel_after_partial_write(file_id: str, destination: Any) -> None:
        destination.write(PDF_BYTES[:16])
        destination.flush()
        raise asyncio.CancelledError

    downloader = FakeTelegramFileDownloader(on_download=cancel_after_partial_write)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )
    baseline = _open_fd_count()

    with pytest.raises(asyncio.CancelledError):
        await handler(event)

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.PENDING
    assert "put_stream" not in storage.calls
    assert list(tmp_path.iterdir()) == []
    await _assert_fd_count_quiescent(baseline)


async def test_cancellation_before_any_chunk_cleans_temp(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    downloader = FakeTelegramFileDownloader(error=asyncio.CancelledError())
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )
    baseline = _open_fd_count()

    with pytest.raises(asyncio.CancelledError):
        await handler(event)

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.PENDING
    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []
    await _assert_fd_count_quiescent(baseline)


async def test_cancellation_while_writer_thread_active_waits_before_close(
    source_files: SourceFileHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    real_fdopen = os.fdopen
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

    def fake_fdopen(fd: int, mode: str, **kwargs: Any) -> Any:
        target = _BlockingTarget(real_fdopen(fd, mode, **kwargs))
        targets.append(target)
        return target

    class _CancellingDownloader:
        async def download(self, file_id: str, destination: Any) -> None:
            destination.write(PDF_BYTES[:16])
            destination.flush()
            for _ in range(400):
                if targets and targets[0].started.is_set():
                    break
                await asyncio.sleep(0.005)
            assert targets and targets[0].started.is_set()
            threading.Timer(0.05, targets[0].release.set).start()
            raise asyncio.CancelledError

    monkeypatch.setattr(worker_module.os, "fdopen", fake_fdopen)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=_CancellingDownloader(),  # type: ignore[arg-type]
        temp_dir=tmp_path,
    )
    baseline = _open_fd_count()

    with pytest.raises(asyncio.CancelledError):
        await handler(event)

    assert len(targets) == 1
    assert targets[0].closed is True
    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.PENDING
    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []
    await _assert_fd_count_quiescent(baseline)


async def test_cancellation_after_writer_finished_during_upload_cleans_temp(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()

    class _BlockingPutStorage(FakeObjectStorage):
        def __init__(self) -> None:
            super().__init__()
            self.put_started = asyncio.Event()
            self.put_release = asyncio.Event()

        async def put_stream(self, *args: Any, **kwargs: Any) -> Any:
            self.put_started.set()
            await self.put_release.wait()
            return await super().put_stream(*args, **kwargs)

    storage = _BlockingPutStorage()
    handler = _handler(
        source_files,
        storage=storage,
        downloader=FakeTelegramFileDownloader(payload=PDF_BYTES),
        temp_dir=tmp_path,
    )
    baseline = _open_fd_count()
    task = asyncio.create_task(handler(event))

    try:
        await asyncio.wait_for(storage.put_started.wait(), timeout=5)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        stored = await source_files.get_source_file(source_file.id)
        assert stored is not None
        assert stored.status is SourceFileStatus.PENDING
        assert storage.objects == {}
        assert list(tmp_path.iterdir()) == []
        await _assert_fd_count_quiescent(baseline)
    finally:
        storage.put_release.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


# --- short-circuits ------------------------------------------------------


async def test_missing_source_file_is_a_noop_without_storage_or_downloader_calls(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    missing_id = uuid.uuid4()
    event = await source_files.create_event(missing_id)
    storage = FakeObjectStorage()
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )

    await handler(event)

    assert downloader.file_ids == []
    assert storage.calls == []
    assert list(tmp_path.iterdir()) == []


async def test_stored_source_file_is_a_noop_without_storage_or_downloader_calls(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, _ = await source_files.register_document()
    await source_files.mark_stored(source_file.id)
    event = await source_files.create_event(source_file.id)
    storage = FakeObjectStorage()
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )

    await handler(event)

    assert downloader.file_ids == []
    assert storage.calls == []
    assert await source_files.items_for_source(source_file.id) == []
    assert list(tmp_path.iterdir()) == []


async def test_failed_source_file_short_circuits_and_deletes_object_best_effort(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, _ = await source_files.register_document()
    await source_files.mark_failed(source_file.id, code="SOURCE_FILE_SIGNATURE_INVALID")
    event = await source_files.create_event(source_file.id)
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, PDF_BYTES)
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )

    await handler(event)

    assert downloader.file_ids == []
    assert storage.put_calls == []
    assert storage.delete_calls == [source_file.storage_key]
    assert storage.objects == {}

    storage.inject_failure("delete", StorageTransientError("delete failed"))
    storage.seed(source_file.storage_key, PDF_BYTES)

    await handler(event)

    assert storage.objects[source_file.storage_key].data == PDF_BYTES
    assert downloader.file_ids == []


# --- malformed payloads --------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({}, id="missing"),
        pytest.param({"source_file_id": 123}, id="non-string"),
        pytest.param({"source_file_id": "not-a-uuid"}, id="invalid-uuid"),
    ],
)
async def test_malformed_payload_raises_permanent_before_any_session(
    source_files: SourceFileHarness,
    payload: dict[str, Any],
) -> None:
    event = await source_files.create_raw_event(
        aggregate_id=uuid.uuid4(),
        payload=payload,
    )
    session_opened = False

    class _ExplodingSessionFactory:
        def __call__(self, **kwargs: Any) -> Any:
            nonlocal session_opened
            session_opened = True
            raise AssertionError("session factory must not be called for malformed payload")

    handler = create_source_file_received_handler(
        _ExplodingSessionFactory(),  # type: ignore[arg-type]
        storage=FakeObjectStorage(),
        downloader=FakeTelegramFileDownloader(payload=PDF_BYTES),
        max_object_bytes=MAX_OBJECT_BYTES,
    )

    with pytest.raises(PermanentOutboxError):
        await handler(event)

    assert session_opened is False


async def test_payload_aggregate_mismatch_fails_without_database_or_storage(
    source_files: SourceFileHarness,
) -> None:
    source_file_id = uuid.uuid4()
    event = await source_files.create_event(
        uuid.uuid4(),
        payload={"source_file_id": str(source_file_id)},
    )
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    storage = FakeObjectStorage()
    handler = _handler(source_files, storage=storage, downloader=downloader)

    with pytest.raises(PermanentOutboxError) as exc_info:
        await handler(event)

    assert "does not match" in str(exc_info.value)
    assert downloader.file_ids == []
    assert storage.calls == []


async def test_non_object_payload_is_marked_failed_by_worker(
    source_files: SourceFileHarness,
) -> None:
    event = await source_files.create_raw_event(
        aggregate_id=uuid.uuid4(),
        payload=["not-a-dict"],
    )
    handler = _handler(source_files)
    worker = _worker(source_files, handler, max_attempts=3)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert processed == 1
    stored_event = await source_files.get_event(event.id)
    assert stored_event is not None
    assert stored_event.status == OutboxEventStatus.FAILED
    assert stored_event.attempt_count == 1
    assert stored_event.last_error is not None
    assert "non-object payload" in stored_event.last_error


async def test_storage_configuration_error_fails_with_dedicated_code(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    storage.inject_failure(
        "put_stream",
        StorageConfigurationError("put_object failed: NoSuchBucket (HTTP 404)"),
    )
    handler = _handler(
        source_files,
        storage=storage,
        downloader=FakeTelegramFileDownloader(payload=PDF_BYTES),
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        STORAGE_CONFIGURATION_ERROR,
    )

    assert storage.objects == {}
    assert storage.put_calls == [(source_file.storage_key, "application/pdf", len(PDF_BYTES))]
    assert list(tmp_path.iterdir()) == []


async def test_temp_file_creation_oserror_fails_with_configuration_error(
    source_files: SourceFileHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file, event = await source_files.register_document()
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    storage = FakeObjectStorage()

    def failing_mkstemp(*args: Any, **kwargs: Any) -> Any:
        raise OSError("No space left on device")

    monkeypatch.setattr(worker_module.tempfile, "mkstemp", failing_mkstemp)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        STORAGE_CONFIGURATION_ERROR,
    )

    assert downloader.file_ids == []
    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []


async def test_temp_file_write_oserror_fails_with_configuration_error(
    source_files: SourceFileHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file, event = await source_files.register_document()
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    storage = FakeObjectStorage()
    real_fdopen = os.fdopen
    targets: list[Any] = []

    class _FailingTarget:
        def __init__(self, real: Any) -> None:
            self._real = real
            self.closed = False

        def write(self, data: bytes) -> None:
            raise OSError("No space left on device")

        def close(self) -> None:
            self.closed = True
            self._real.close()

    def fake_fdopen(fd: int, mode: str, **kwargs: Any) -> Any:
        target = _FailingTarget(real_fdopen(fd, mode, **kwargs))
        targets.append(target)
        return target

    monkeypatch.setattr(worker_module.os, "fdopen", fake_fdopen)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        STORAGE_CONFIGURATION_ERROR,
    )

    assert downloader.file_ids == [source_file.telegram_file_id]
    assert storage.put_calls == []
    assert len(targets) == 1
    assert targets[0].closed is True
    assert list(tmp_path.iterdir()) == []


async def test_memory_error_is_mapped_to_retryable_code(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    downloader = FakeTelegramFileDownloader(
        payload=PDF_BYTES,
        error=MemoryError("simulated oom"),
    )
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,
        temp_dir=tmp_path,
    )
    worker = _worker(source_files, handler, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored_event = await source_files.get_event(event.id)
    assert stored_event is not None
    assert stored_event.status == OutboxEventStatus.PENDING
    assert stored_event.attempt_count == 1
    assert stored_event.last_error is not None
    assert SOURCE_FILE_MEMORY in stored_event.last_error

    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.PENDING
    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []

    downloader.error = None
    await source_files.make_available(event.id)
    await asyncio.wait_for(worker.run_once(), timeout=5)

    retried = await source_files.get_event(event.id)
    assert retried is not None
    assert retried.status == OutboxEventStatus.PROCESSED
    stored_after = await source_files.get_source_file(source_file.id)
    assert stored_after is not None
    assert stored_after.status is SourceFileStatus.STORED


async def test_worker_streams_download_to_disk_with_bounded_buffer(
    source_files: SourceFileHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file, event = await source_files.register_document()
    main_thread = threading.get_ident()
    sync_threads: dict[str, int] = {}
    write_threads: list[int] = []
    sizes_during_download: list[int] = []
    split = len(PDF_BYTES) // 2

    real_mkstemp = worker_module.tempfile.mkstemp
    real_signature = worker_module._has_pdf_signature
    real_open_read = worker_module._open_temp_for_read
    real_fdopen = os.fdopen

    def recording_mkstemp(*args: Any, **kwargs: Any) -> Any:
        sync_threads["mkstemp"] = threading.get_ident()
        return real_mkstemp(*args, **kwargs)

    def recording_signature(path: Any) -> bool:
        sync_threads["signature"] = threading.get_ident()
        return real_signature(path)

    def recording_open_read(path: Any) -> Any:
        sync_threads["upload_open"] = threading.get_ident()
        return real_open_read(path)

    class _ThreadRecordingTarget:
        def __init__(self, real: Any) -> None:
            self._real = real

        def write(self, data: bytes) -> Any:
            write_threads.append(threading.get_ident())
            return self._real.write(data)

        def close(self) -> None:
            self._real.close()

    def recording_fdopen(fd: int, mode: str, **kwargs: Any) -> Any:
        return _ThreadRecordingTarget(real_fdopen(fd, mode, **kwargs))

    class _StreamingDownloader:
        async def download(self, file_id: str, destination: Any) -> None:
            destination.write(PDF_BYTES[:split])
            destination.flush()
            for _ in range(200):
                entries = list(tmp_path.iterdir())
                if entries and entries[0].stat().st_size >= split:
                    break
                await asyncio.sleep(0.005)
            entries = list(tmp_path.iterdir())
            assert len(entries) == 1
            sizes_during_download.append(entries[0].stat().st_size)
            destination.write(PDF_BYTES[split:])
            destination.flush()
            for _ in range(200):
                entries = list(tmp_path.iterdir())
                if entries and entries[0].stat().st_size >= len(PDF_BYTES):
                    break
                await asyncio.sleep(0.005)
            entries = list(tmp_path.iterdir())
            assert len(entries) == 1
            sizes_during_download.append(entries[0].stat().st_size)

    monkeypatch.setattr(worker_module.tempfile, "mkstemp", recording_mkstemp)
    monkeypatch.setattr(worker_module, "_has_pdf_signature", recording_signature)
    monkeypatch.setattr(worker_module, "_open_temp_for_read", recording_open_read)
    monkeypatch.setattr(worker_module.os, "fdopen", recording_fdopen)

    handler = _handler(
        source_files,
        storage=FakeObjectStorage(),
        downloader=_StreamingDownloader(),  # type: ignore[arg-type]
        temp_dir=tmp_path,
    )

    await handler(event)

    assert sizes_during_download[0] == split
    assert sizes_during_download[1] == len(PDF_BYTES)
    assert sizes_during_download[0] < sizes_during_download[1]
    assert write_threads
    assert all(ident != main_thread for ident in write_threads)
    # Short syscalls run synchronously on the event-loop thread (no ownership
    # transfer across a cancellable await).
    assert sync_threads == {
        "mkstemp": main_thread,
        "signature": main_thread,
        "upload_open": main_thread,
    }
    stored = await source_files.get_source_file(source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED
    assert stored.sha256 == PDF_SHA256
    assert list(tmp_path.iterdir()) == []


def test_bounded_writer_memory_is_bounded_and_backpressures() -> None:
    chunk = b"x" * 1024
    chunk_count = 10

    class _SlowTarget:
        def __init__(self) -> None:
            self.release = threading.Event()
            self.started = threading.Event()
            self.writes: list[bytes] = []

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            self.started.set()
            self.release.wait(timeout=2)
            return len(data)

        def close(self) -> None:
            pass

    target = _SlowTarget()
    writer = worker_module._BoundedHashingWriter(
        target,  # type: ignore[arg-type]
        max_bytes=chunk_count * len(chunk),
    )
    observed_max = 0
    lock = threading.Lock()

    def produce() -> None:
        nonlocal observed_max
        for _ in range(chunk_count):
            writer.write(chunk)
            with lock:
                observed_max = max(observed_max, writer.buffered_bytes)

    producer = threading.Thread(target=produce)
    producer.start()

    try:
        assert target.started.wait(timeout=1)
        time.sleep(0.05)
        assert producer.is_alive()
        # queue capacity + in-flight write + producer chunk waiting on put
        bound = (worker_module._WRITER_QUEUE_MAX_CHUNKS + 2) * len(chunk)
        assert writer.buffered_bytes <= bound
        assert observed_max <= bound

        target.release.set()
        producer.join(timeout=2)
        assert not producer.is_alive()

        size, digest = writer.finish()
        assert size == chunk_count * len(chunk)
        assert digest == hashlib.sha256(chunk * chunk_count).hexdigest()
        assert writer.buffered_bytes == 0
        assert target.writes == [chunk] * chunk_count
    finally:
        target.release.set()
        writer.abort()


def test_bounded_writer_propagates_memory_error_from_writer_thread() -> None:
    class _OomTarget:
        def write(self, data: bytes) -> int:
            raise MemoryError("simulated writer oom")

        def close(self) -> None:
            pass

    writer = worker_module._BoundedHashingWriter(
        _OomTarget(),  # type: ignore[arg-type]
        max_bytes=1024,
    )
    try:
        writer.write(b"x" * 10)
        with pytest.raises(MemoryError):
            writer.finish()
    finally:
        writer.abort()


async def test_aiogram_downloader_propagates_bounded_writer_abort(
    source_files: SourceFileHarness,
    tmp_path: Any,
) -> None:
    source_file, event = await source_files.register_document(declared_size_bytes=None)

    class _OversizeBot:
        async def get_file(self, file_id: str) -> Any:
            return SimpleNamespace(file_path="documents/file.pdf")

        async def download_file(
            self,
            file_path: str,
            destination: Any,
            seek: bool = True,
            **kwargs: Any,
        ) -> None:
            destination.write(PDF_BYTES)
            destination.flush()

    downloader = AiogramFileDownloader(_OversizeBot())  # type: ignore[arg-type]
    storage = FakeObjectStorage()
    handler = _handler(
        source_files,
        storage=storage,
        downloader=downloader,  # type: ignore[arg-type]
        max_object_bytes=10,
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        SOURCE_FILE_TOO_LARGE,
    )

    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []


async def test_writer_backpressure_deadline_is_bounded_with_bounded_loop_stall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadline = 0.2
    monkeypatch.setattr(worker_module, "_WRITER_BACKPRESSURE_DEADLINE_SECONDS", deadline)
    monkeypatch.setattr(worker_module, "_WRITER_QUEUE_PUT_TIMEOUT", 0.02)

    class _StuckTarget:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.release = threading.Event()

        def write(self, data: bytes) -> int:
            self.started.set()
            self.release.wait(timeout=5)
            return len(data)

        def close(self) -> None:
            pass

    target = _StuckTarget()
    writer = worker_module._BoundedHashingWriter(
        target,  # type: ignore[arg-type]
        max_bytes=1024 * 1024,
    )
    ticks = 0
    stop = False

    async def ticker() -> None:
        nonlocal ticks
        while not stop:
            ticks += 1
            await asyncio.sleep(0.005)

    ticker_task = asyncio.create_task(ticker())
    try:
        await asyncio.sleep(0.02)
        writer.write(b"a" * 16)
        for _ in range(400):
            if target.started.is_set():
                break
            await asyncio.sleep(0.005)
        assert target.started.is_set()
        for _ in range(worker_module._WRITER_QUEUE_MAX_CHUNKS):
            writer.write(b"b" * 16)
        ticks_before = ticks
        assert ticks_before >= 1

        loop = asyncio.get_running_loop()
        started_at = loop.time()
        with pytest.raises(SourceFileBackpressureError) as exc_info:
            writer.write(b"c" * 16)
        elapsed = loop.time() - started_at

        assert exc_info.value.code == SOURCE_FILE_BACKPRESSURE
        # Synchronous write() blocks the loop only for the bounded deadline;
        # the ticker runs before and after (not concurrently during sync put).
        assert deadline * 0.8 <= elapsed <= deadline + 0.5
        await asyncio.sleep(0.02)
        assert ticks > ticks_before
    finally:
        stop = True
        await ticker_task
        target.release.set()
        writer.abort(timeout=1.0)


async def test_backpressure_handler_leaves_source_pending_and_event_retryable(
    source_files: SourceFileHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker_module, "_WRITER_BACKPRESSURE_DEADLINE_SECONDS", 0.1)
    monkeypatch.setattr(worker_module, "_WRITER_QUEUE_PUT_TIMEOUT", 0.01)
    monkeypatch.setattr(worker_module, "_WRITER_SHUTDOWN_TIMEOUT_SECONDS", 0.1)
    source_file, event = await source_files.register_document(declared_size_bytes=None)
    storage = FakeObjectStorage()
    real_fdopen = os.fdopen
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

    def fake_fdopen(fd: int, mode: str, **kwargs: Any) -> Any:
        target = _StuckTarget(real_fdopen(fd, mode, **kwargs))
        targets.append(target)
        return target

    class _BackpressureDownloader:
        async def download(self, file_id: str, destination: Any) -> None:
            destination.write(b"x" * 16)
            destination.flush()
            for _ in range(400):
                if targets and targets[0].started.is_set():
                    break
                await asyncio.sleep(0.005)
            assert targets and targets[0].started.is_set()
            for _ in range(worker_module._WRITER_QUEUE_MAX_CHUNKS + 1):
                destination.write(b"y" * 16)

    monkeypatch.setattr(worker_module.os, "fdopen", fake_fdopen)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=_BackpressureDownloader(),  # type: ignore[arg-type]
        temp_dir=tmp_path,
    )
    worker = _worker(source_files, handler, max_attempts=3)

    try:
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            await asyncio.wait_for(worker.run_once(), timeout=3)

        stored_event = await source_files.get_event(event.id)
        assert stored_event is not None
        assert stored_event.status == OutboxEventStatus.PENDING
        assert stored_event.attempt_count == 1
        assert stored_event.last_error is not None
        assert SOURCE_FILE_BACKPRESSURE in stored_event.last_error

        stored = await source_files.get_source_file(source_file.id)
        assert stored is not None
        assert stored.status is SourceFileStatus.PENDING
        assert storage.put_calls == []
        # Stuck writer fallback: temp file + open descriptor are left behind.
        assert len(list(tmp_path.iterdir())) == 1
        assert targets[0].closed is False
        warnings = [record.getMessage() for record in caplog.records]
        assert any("leaving temp file" in message for message in warnings)
    finally:
        if targets:
            targets[0].release.set()
        await asyncio.sleep(0.05)
        if targets and not targets[0].closed:
            targets[0].close()
        for entry in tmp_path.iterdir():
            entry.unlink(missing_ok=True)


async def test_finish_timeout_logs_and_leaves_temp_file_for_operator(
    source_files: SourceFileHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker_module, "_WRITER_SHUTDOWN_TIMEOUT_SECONDS", 0.1)
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    real_fdopen = os.fdopen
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

    def fake_fdopen(fd: int, mode: str, **kwargs: Any) -> Any:
        target = _StuckTarget(real_fdopen(fd, mode, **kwargs))
        targets.append(target)
        return target

    class _OneChunkDownloader:
        async def download(self, file_id: str, destination: Any) -> None:
            destination.write(PDF_BYTES)
            destination.flush()
            for _ in range(400):
                if targets and targets[0].started.is_set():
                    break
                await asyncio.sleep(0.005)
            assert targets and targets[0].started.is_set()

    monkeypatch.setattr(worker_module.os, "fdopen", fake_fdopen)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=_OneChunkDownloader(),  # type: ignore[arg-type]
        temp_dir=tmp_path,
    )
    loop = asyncio.get_running_loop()

    try:
        started_at = loop.time()
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            with pytest.raises(SourceFileWriterTimeoutError) as exc_info:
                await asyncio.wait_for(handler(event), timeout=1.5)
        elapsed = loop.time() - started_at

        assert exc_info.value.code == SOURCE_FILE_WRITER_TIMEOUT
        assert elapsed < 1.0
        assert targets[0].closed is False
        assert len(list(tmp_path.iterdir())) == 1
        stored = await source_files.get_source_file(source_file.id)
        assert stored is not None
        assert stored.status is SourceFileStatus.PENDING
        warnings = [record.getMessage() for record in caplog.records]
        assert any("leaving temp file" in message for message in warnings)
        assert any("operator cleanup" in message for message in warnings)
    finally:
        if targets:
            targets[0].release.set()
        await asyncio.sleep(0.05)
        if targets and not targets[0].closed:
            targets[0].close()
        for entry in tmp_path.iterdir():
            entry.unlink(missing_ok=True)


async def test_abort_timeout_on_cancel_logs_and_leaves_temp_file(
    source_files: SourceFileHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker_module, "_WRITER_SHUTDOWN_TIMEOUT_SECONDS", 0.1)
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    real_fdopen = os.fdopen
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

    def fake_fdopen(fd: int, mode: str, **kwargs: Any) -> Any:
        target = _StuckTarget(real_fdopen(fd, mode, **kwargs))
        targets.append(target)
        return target

    class _CancelDownloader:
        async def download(self, file_id: str, destination: Any) -> None:
            destination.write(PDF_BYTES)
            destination.flush()
            for _ in range(400):
                if targets and targets[0].started.is_set():
                    break
                await asyncio.sleep(0.005)
            assert targets and targets[0].started.is_set()
            raise asyncio.CancelledError

    monkeypatch.setattr(worker_module.os, "fdopen", fake_fdopen)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=_CancelDownloader(),  # type: ignore[arg-type]
        temp_dir=tmp_path,
    )
    loop = asyncio.get_running_loop()

    try:
        started_at = loop.time()
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(handler(event), timeout=1.5)
        elapsed = loop.time() - started_at

        assert elapsed < 1.0
        assert targets[0].closed is False
        assert len(list(tmp_path.iterdir())) == 1
        stored = await source_files.get_source_file(source_file.id)
        assert stored is not None
        assert stored.status is SourceFileStatus.PENDING
        warnings = [record.getMessage() for record in caplog.records]
        assert any("leaving temp file" in message for message in warnings)
    finally:
        if targets:
            targets[0].release.set()
        await asyncio.sleep(0.05)
        if targets and not targets[0].closed:
            targets[0].close()
        for entry in tmp_path.iterdir():
            entry.unlink(missing_ok=True)


async def test_close_failure_is_retried_in_finally(
    source_files: SourceFileHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file, event = await source_files.register_document()
    storage = FakeObjectStorage()
    real_fdopen = os.fdopen
    targets: list[Any] = []

    class _FlakyCloseTarget:
        def __init__(self, real: Any) -> None:
            self._real = real
            self.close_calls = 0
            self.closed = False

        def write(self, data: bytes) -> Any:
            return self._real.write(data)

        def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                raise OSError("first close failed")
            self.closed = True
            self._real.close()

    def fake_fdopen(fd: int, mode: str, **kwargs: Any) -> Any:
        target = _FlakyCloseTarget(real_fdopen(fd, mode, **kwargs))
        targets.append(target)
        return target

    monkeypatch.setattr(worker_module.os, "fdopen", fake_fdopen)
    handler = _handler(
        source_files,
        storage=storage,
        downloader=FakeTelegramFileDownloader(payload=PDF_BYTES),
        temp_dir=tmp_path,
    )

    await _expect_terminal(
        source_files,
        handler,
        event,
        source_file.id,
        STORAGE_CONFIGURATION_ERROR,
    )

    assert len(targets) == 1
    assert targets[0].close_calls == 2
    assert targets[0].closed is True
    assert storage.put_calls == []
    assert list(tmp_path.iterdir()) == []


def test_writer_arbitrary_exception_is_wrapped_as_temp_write_error() -> None:
    class _BoomTarget:
        def write(self, data: bytes) -> int:
            raise RuntimeError("custom writer failure")

        def close(self) -> None:
            pass

    writer = worker_module._BoundedHashingWriter(
        _BoomTarget(),  # type: ignore[arg-type]
        max_bytes=1024,
    )
    try:
        writer.write(b"x")
        with pytest.raises(worker_module._TempFileWriteError) as exc_info:
            writer.finish()
        assert "RuntimeError" in str(exc_info.value)
    finally:
        writer.abort()
