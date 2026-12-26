import asyncio
import uuid
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content import normalize
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.models.user import User
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.schemas.source_files import TelegramDocumentCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.content_extraction import (
    EXTRACTION_REQUESTED_EVENT_TYPE,
    KNOWLEDGE_ITEM_AGGREGATE_TYPE,
)
from memory_vault.services.source_files import (
    SOURCE_FILE_AGGREGATE_TYPE,
    SOURCE_FILE_RECEIVED_EVENT_TYPE,
    SourceFileService,
    clean_filename_title,
)
from memory_vault.storage.keys import make_source_file_key

SessionFactory = async_sessionmaker[AsyncSession]

_VALID_SHA256 = "c" * 64


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _document_data(**overrides: Any) -> TelegramDocumentCreate:
    values: dict[str, Any] = {
        "telegram_update_id": _unique_telegram_id(),
        "telegram_chat_id": _unique_telegram_id(),
        "telegram_message_id": _unique_telegram_id(),
        "file_id": "telegram-file-id",
        "file_unique_id": uuid.uuid4().hex[:32],
        "original_filename": "Report.pdf",
        "declared_mime_type": "application/pdf",
        "declared_size_bytes": 2048,
        "user": TelegramUserCreate(
            telegram_user_id=_unique_telegram_id(),
            first_name="Alice",
            username="alice",
        ),
    }
    values.update(overrides)
    return TelegramDocumentCreate(**values)


async def _register(
    session_factory: SessionFactory,
    data: TelegramDocumentCreate,
) -> SourceFile | None:
    async with session_factory() as session:
        return await SourceFileService(session).register_incoming_document(data)


async def _source_files_for_user(
    session_factory: SessionFactory,
    user_id: uuid.UUID,
) -> list[SourceFile]:
    async with session_factory() as session:
        rows = await session.scalars(select(SourceFile).where(SourceFile.user_id == user_id))
        return list(rows.all())


async def _events_for_aggregate(
    session_factory: SessionFactory,
    aggregate_id: uuid.UUID,
) -> list[OutboxEvent]:
    async with session_factory() as session:
        rows = await session.scalars(
            select(OutboxEvent).where(OutboxEvent.aggregate_id == aggregate_id)
        )
        return list(rows.all())


async def _get_source_file(
    session_factory: SessionFactory,
    source_file_id: uuid.UUID,
) -> SourceFile | None:
    async with session_factory() as session:
        return await session.get(SourceFile, source_file_id)


async def _items_for_source(
    session_factory: SessionFactory,
    source_id: uuid.UUID,
) -> list[KnowledgeItem]:
    async with session_factory() as session:
        rows = await session.scalars(
            select(KnowledgeItem).where(
                KnowledgeItem.source_type == KnowledgeSourceType.PDF,
                KnowledgeItem.source_id == source_id,
            )
        )
        return list(rows.all())


async def _count_extraction_events(
    session_factory: SessionFactory,
    event_ids: list[uuid.UUID],
) -> int:
    async with session_factory() as session:
        total = await session.scalar(
            select(func.count())
            .select_from(OutboxEvent)
            .where(
                OutboxEvent.event_type == EXTRACTION_REQUESTED_EVENT_TYPE,
                OutboxEvent.aggregate_id.in_(event_ids),
            )
        )
    return int(total or 0)


# --- schema validation ----------------------------------------------------


def test_document_schema_accepts_optional_fields_absent() -> None:
    data = TelegramDocumentCreate(
        telegram_update_id=1,
        telegram_chat_id=-100,
        telegram_message_id=2,
        file_id="f",
        file_unique_id="u",
        user=TelegramUserCreate(telegram_user_id=1, first_name="A"),
    )

    assert data.original_filename is None
    assert data.declared_mime_type is None
    assert data.declared_size_bytes is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("telegram_update_id", 0),
        ("telegram_update_id", -1),
        ("telegram_message_id", 0),
        ("file_id", ""),
        ("file_unique_id", ""),
        ("declared_size_bytes", 0),
        ("declared_size_bytes", -1),
        ("declared_size_bytes", 2 * 1024 * 1024 * 1024 + 1),
    ],
)
def test_document_schema_rejects_invalid_values(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        _document_data(**{field: value})


def test_document_schema_accepts_declared_size_at_bounds() -> None:
    small = _document_data(declared_size_bytes=1)
    large = _document_data(declared_size_bytes=2 * 1024 * 1024 * 1024)

    assert small.declared_size_bytes == 1
    assert large.declared_size_bytes == 2 * 1024 * 1024 * 1024


# --- register_incoming_document ------------------------------------------


async def test_register_creates_source_file_and_outbox_event_in_one_txn(
    session_factory: SessionFactory,
) -> None:
    data = _document_data()

    async with session_factory() as session:
        result = await SourceFileService(session).register_incoming_document(data)

    assert result is not None
    assert result.status is SourceFileStatus.PENDING
    assert result.telegram_update_id == data.telegram_update_id
    assert result.telegram_chat_id == data.telegram_chat_id
    assert result.telegram_message_id == data.telegram_message_id
    assert result.telegram_file_id == data.file_id
    assert result.telegram_file_unique_id == data.file_unique_id
    assert result.original_filename == "Report.pdf"
    assert result.declared_mime_type == "application/pdf"
    assert result.declared_size_bytes == 2048
    assert result.storage_key == make_source_file_key(result.user_id, result.id)
    assert result.detected_mime_type is None
    assert result.actual_size_bytes is None
    assert result.sha256 is None
    assert result.error_code is None
    assert result.error_message is None

    events = await _events_for_aggregate(session_factory, result.id)
    assert len(events) == 1
    event = events[0]
    assert event.event_type == SOURCE_FILE_RECEIVED_EVENT_TYPE
    assert event.aggregate_type == SOURCE_FILE_AGGREGATE_TYPE
    assert event.aggregate_id == result.id
    assert event.payload == {"source_file_id": str(result.id)}


async def test_register_upserts_user(session_factory: SessionFactory) -> None:
    user = TelegramUserCreate(
        telegram_user_id=_unique_telegram_id(),
        first_name="Original",
        username="original",
    )
    data = _document_data(user=user)

    created = await _register(session_factory, data)
    assert created is not None

    async with session_factory() as session:
        stored_user = await session.get(User, created.user_id)
        assert stored_user is not None
        assert stored_user.first_name == "Original"

    updated_data = _document_data(
        user=TelegramUserCreate(
            telegram_user_id=user.telegram_user_id,
            first_name="Renamed",
            username="renamed",
        )
    )
    updated = await _register(session_factory, updated_data)

    assert updated is not None
    assert updated.user_id == created.user_id

    async with session_factory() as session:
        refreshed = await session.get(User, created.user_id)
        assert refreshed is not None
        assert refreshed.first_name == "Renamed"


async def test_duplicate_update_returns_none_and_creates_no_event(
    session_factory: SessionFactory,
) -> None:
    update_id = _unique_telegram_id()
    data = _document_data(telegram_update_id=update_id)
    first = await _register(session_factory, data)
    assert first is not None

    duplicate = await _register(session_factory, data)

    assert duplicate is None
    assert len(await _source_files_for_user(session_factory, first.user_id)) == 1
    assert len(await _events_for_aggregate(session_factory, first.id)) == 1


async def test_duplicate_chat_message_returns_none_and_creates_no_event(
    session_factory: SessionFactory,
) -> None:
    chat_id = _unique_telegram_id()
    message_id = _unique_telegram_id()
    first = await _register(
        session_factory,
        _document_data(telegram_chat_id=chat_id, telegram_message_id=message_id),
    )
    assert first is not None

    duplicate = await _register(
        session_factory,
        _document_data(
            telegram_chat_id=chat_id,
            telegram_message_id=message_id,
            telegram_update_id=_unique_telegram_id(),
        ),
    )

    assert duplicate is None
    assert len(await _source_files_for_user(session_factory, first.user_id)) == 1
    assert len(await _events_for_aggregate(session_factory, first.id)) == 1


async def test_same_file_unique_id_in_new_message_creates_new_row_and_event(
    session_factory: SessionFactory,
) -> None:
    file_unique_id = uuid.uuid4().hex[:32]
    first = await _register(
        session_factory,
        _document_data(file_unique_id=file_unique_id),
    )
    assert first is not None
    second = await _register(
        session_factory,
        _document_data(file_unique_id=file_unique_id),
    )

    assert second is not None
    assert second.id != first.id
    assert second.storage_key != first.storage_key
    assert len(await _events_for_aggregate(session_factory, first.id)) == 1
    assert len(await _events_for_aggregate(session_factory, second.id)) == 1


async def test_register_rolls_back_everything_if_outbox_insert_fails(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    telegram_user_id = _unique_telegram_id()
    data = _document_data(
        user=TelegramUserCreate(telegram_user_id=telegram_user_id, first_name="A")
    )

    async def failing_create(self: OutboxRepository, **kwargs: Any) -> Any:
        raise RuntimeError("outbox failed")

    monkeypatch.setattr(OutboxRepository, "create", failing_create)

    with pytest.raises(RuntimeError, match="outbox failed"):
        await _register(session_factory, data)

    async with session_factory() as session:
        source_files = await session.scalar(select(func.count()).select_from(SourceFile))
        events = await session.scalar(select(func.count()).select_from(OutboxEvent))
        users = await session.scalar(
            select(func.count()).select_from(User).where(User.telegram_user_id == telegram_user_id)
        )

    assert source_files == 0
    assert events == 0
    assert users == 0


async def test_concurrent_duplicate_registration_creates_one_row_and_event(
    engine: AsyncEngine,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    data = _document_data()
    barrier = asyncio.Barrier(2)

    async def register() -> SourceFile | None:
        async with session_factory() as session:
            await barrier.wait()
            return await SourceFileService(session).register_incoming_document(data)

    results = await asyncio.gather(register(), register())
    try:
        created = [result for result in results if result is not None]

        assert len(created) == 1

        async with session_factory() as session:
            rows = await session.scalars(
                select(SourceFile).where(SourceFile.telegram_update_id == data.telegram_update_id)
            )
            rows_list = list(rows.all())
            events = await session.scalars(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == SOURCE_FILE_RECEIVED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == created[0].id,
                )
            )

        assert len(rows_list) == 1
        assert len(list(events.all())) == 1
    finally:
        async with session_factory() as session:
            await session.execute(
                delete(OutboxEvent).where(
                    OutboxEvent.aggregate_id.in_(
                        select(SourceFile.id).where(
                            SourceFile.telegram_update_id == data.telegram_update_id
                        )
                    )
                )
            )
            await session.execute(
                delete(User).where(
                    User.id.in_(
                        select(SourceFile.user_id).where(
                            SourceFile.telegram_update_id == data.telegram_update_id
                        )
                    )
                )
            )
            await session.commit()


# --- finalize_stored -------------------------------------------------------


async def test_finalize_stored_marks_stored_and_creates_item_and_event(
    session_factory: SessionFactory,
) -> None:
    data = _document_data(original_filename="  Report\x1f name.pdf  ")
    source_file = await _register(session_factory, data)
    assert source_file is not None

    async with session_factory() as session:
        async with session.begin():
            finalized = await SourceFileService(session).finalize_stored(
                source_file.id,
                detected_mime_type="application/pdf",
                actual_size_bytes=4096,
                sha256=_VALID_SHA256,
            )

    assert finalized is not None
    assert finalized.status is SourceFileStatus.STORED
    assert finalized.detected_mime_type == "application/pdf"
    assert finalized.actual_size_bytes == 4096
    assert finalized.sha256 == _VALID_SHA256
    assert finalized.error_code is None
    assert finalized.error_message is None

    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED

    items = await _items_for_source(session_factory, source_file.id)
    assert len(items) == 1
    item = items[0]
    expected_content = f"source_file:{source_file.id}"
    assert item.user_id == source_file.user_id
    assert item.source_type is KnowledgeSourceType.PDF
    assert item.source_id == source_file.id
    assert item.content == expected_content
    assert item.content_hash == normalize(expected_content).content_hash
    assert item.title == "Report name.pdf"
    assert item.status is KnowledgeItemStatus.PENDING

    events = await _events_for_aggregate(session_factory, item.id)
    assert len(events) == 1
    event = events[0]
    assert event.event_type == EXTRACTION_REQUESTED_EVENT_TYPE
    assert event.aggregate_type == KNOWLEDGE_ITEM_AGGREGATE_TYPE
    assert event.aggregate_id == item.id
    assert event.payload == {"knowledge_item_id": str(item.id)}


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("\x00\x01\x02", None),
        ("doc.pdf", "doc.pdf"),
        ("  doc.pdf  ", "doc.pdf"),
        ("a\x00b\x1fc\n.pdf", "abc.pdf"),
        ("отчёт.pdf", "отчёт.pdf"),
        ("x" * 300, "x" * 255),
        ("  " + "y" * 300 + "  ", "y" * 255),
    ],
)
def test_clean_filename_title(filename: str | None, expected: str | None) -> None:
    assert clean_filename_title(filename) == expected


async def test_finalize_stored_is_idempotent_for_stored_row(
    session_factory: SessionFactory,
) -> None:
    source_file = await _register(session_factory, _document_data(original_filename=None))
    assert source_file is not None

    async with session_factory() as session:
        async with session.begin():
            first = await SourceFileService(session).finalize_stored(
                source_file.id,
                detected_mime_type="application/pdf",
                actual_size_bytes=100,
                sha256=_VALID_SHA256,
            )
    async with session_factory() as session:
        async with session.begin():
            second = await SourceFileService(session).finalize_stored(
                source_file.id,
                detected_mime_type="application/pdf",
                actual_size_bytes=999,
                sha256="d" * 64,
            )

    assert first is not None
    assert second is None

    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.actual_size_bytes == 100
    assert stored.sha256 == _VALID_SHA256

    items = await _items_for_source(session_factory, source_file.id)
    assert len(items) == 1
    assert items[0].title is None
    assert await _count_extraction_events(session_factory, [items[0].id]) == 1


async def test_finalize_stored_missing_row_returns_none(
    session_factory: SessionFactory,
) -> None:
    async with session_factory() as session:
        async with session.begin():
            result = await SourceFileService(session).finalize_stored(
                uuid.uuid4(),
                detected_mime_type="application/pdf",
                actual_size_bytes=1,
                sha256=_VALID_SHA256,
            )

    assert result is None


async def test_finalize_stored_failed_row_is_noop(session_factory: SessionFactory) -> None:
    source_file = await _register(session_factory, _document_data())
    assert source_file is not None

    from memory_vault.repositories.source_files import SourceFileRepository

    async with session_factory() as session:
        await SourceFileRepository(session).mark_failed(
            source_file.id,
            error_code="TEST_FAILED",
            error_message="boom",
        )
        await session.commit()

    async with session_factory() as session:
        async with session.begin():
            result = await SourceFileService(session).finalize_stored(
                source_file.id,
                detected_mime_type="application/pdf",
                actual_size_bytes=1,
                sha256=_VALID_SHA256,
            )

    assert result is None
    assert await _items_for_source(session_factory, source_file.id) == []
    still_failed = await _get_source_file(session_factory, source_file.id)
    assert still_failed is not None
    assert still_failed.status is SourceFileStatus.FAILED
    assert still_failed.error_code == "TEST_FAILED"
    assert still_failed.sha256 is None
    assert still_failed.actual_size_bytes is None


async def test_finalize_stored_existing_item_creates_no_duplicate_event(
    session_factory: SessionFactory,
) -> None:
    source_file = await _register(session_factory, _document_data())
    assert source_file is not None
    existing_content = f"source_file:{source_file.id}"

    async with session_factory() as session:
        existing = KnowledgeItem(
            user_id=source_file.user_id,
            source_type=KnowledgeSourceType.PDF,
            source_id=source_file.id,
            title="Existing title",
            content=existing_content,
            content_hash=normalize(existing_content).content_hash,
        )
        session.add(existing)
        await session.commit()
        await session.refresh(existing)

    async with session_factory() as session:
        async with session.begin():
            finalized = await SourceFileService(session).finalize_stored(
                source_file.id,
                detected_mime_type="application/pdf",
                actual_size_bytes=50,
                sha256=_VALID_SHA256,
            )

    assert finalized is not None
    assert finalized.status is SourceFileStatus.STORED

    items = await _items_for_source(session_factory, source_file.id)
    assert len(items) == 1
    assert items[0].id == existing.id
    assert items[0].title == "Existing title"
    assert await _count_extraction_events(session_factory, [existing.id]) == 0


async def test_finalize_stored_rolls_back_on_event_failure(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file = await _register(session_factory, _document_data())
    assert source_file is not None

    async def failing_create(self: OutboxRepository, **kwargs: Any) -> Any:
        raise RuntimeError("event failed")

    monkeypatch.setattr(OutboxRepository, "create", failing_create)

    with pytest.raises(RuntimeError, match="event failed"):
        async with session_factory() as session:
            async with session.begin():
                await SourceFileService(session).finalize_stored(
                    source_file.id,
                    detected_mime_type="application/pdf",
                    actual_size_bytes=50,
                    sha256=_VALID_SHA256,
                )

    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.PENDING
    assert stored.actual_size_bytes is None
    assert stored.sha256 is None
    assert await _items_for_source(session_factory, source_file.id) == []
