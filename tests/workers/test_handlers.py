import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from fakes.storage import FakeObjectStorage
from fakes.telegram import FakeTelegramFileDownloader
from memory_vault.content import normalize
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import KnowledgeItem
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.saved_message import SavedMessage
from memory_vault.models.user import User
from memory_vault.repositories.knowledge_items import KnowledgeItemRepository
from memory_vault.repositories.saved_messages import SavedMessageRepository
from memory_vault.schemas.messages import TelegramMessageCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.content_chunking import (
    CHUNKING_REQUESTED_EVENT_TYPE,
    CONTENT_CHUNKED_EVENT_TYPE,
)
from memory_vault.services.content_embedding import (
    EMBEDDING_REQUESTED_EVENT_TYPE,
    EMBEDDINGS_COMPLETED_EVENT_TYPE,
)
from memory_vault.services.content_extraction import (
    EXTRACTION_REQUESTED_EVENT_TYPE,
    KNOWLEDGE_ITEM_AGGREGATE_TYPE,
)
from memory_vault.services.outbox import OutboxService
from memory_vault.services.saved_messages import (
    MESSAGE_RECEIVED_EVENT_TYPE,
    SAVED_MESSAGE_AGGREGATE_TYPE,
    SavedMessageService,
)
from memory_vault.services.source_files import SOURCE_FILE_RECEIVED_EVENT_TYPE
from memory_vault.workers.handlers import create_outbox_handlers
from memory_vault.workers.message_received import create_message_received_handler
from memory_vault.workers.outbox_worker import OutboxWorker

SessionFactory = async_sessionmaker[AsyncSession]
HANDLER_LOGGER = "memory_vault.workers.message_received"
MAX_OBJECT_BYTES = 20 * 1024 * 1024


def _handlers(harness: HandlerHarness) -> dict[str, Any]:
    return create_outbox_handlers(
        harness.session_factory,
        storage=FakeObjectStorage(),
        telegram_downloader=FakeTelegramFileDownloader(),
        max_object_bytes=MAX_OBJECT_BYTES,
    )


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


class HandlerHarness:
    """Real-database helper for the outbox handler tests.

    The ``session_factory`` fixture binds every session to one connection, but
    the worker's heartbeat and the handler open sessions concurrently, so these
    tests use a ``NullPool`` engine instead.
    """

    def __init__(self, session_factory: SessionFactory) -> None:
        self.session_factory = session_factory
        self.event_ids: list[uuid.UUID] = []
        self.message_ids: list[uuid.UUID] = []
        self.user_ids: list[uuid.UUID] = []

    async def create_event(
        self,
        *,
        aggregate_id: uuid.UUID,
        payload: dict[str, Any],
    ) -> OutboxEvent:
        async with self.session_factory() as session:
            event = await OutboxService(session).create_event(
                event_type=MESSAGE_RECEIVED_EVENT_TYPE,
                aggregate_type=SAVED_MESSAGE_AGGREGATE_TYPE,
                aggregate_id=aggregate_id,
                payload=payload,
            )

        self.event_ids.append(event.id)

        return event

    async def create_raw_event(
        self,
        *,
        aggregate_id: uuid.UUID,
        payload: Any,
    ) -> OutboxEvent:
        # The outbox service requires a dict payload, so malformed non-object
        # payloads are inserted via the model directly.
        async with self.session_factory() as session:
            event = OutboxEvent(
                event_type=MESSAGE_RECEIVED_EVENT_TYPE,
                aggregate_type=SAVED_MESSAGE_AGGREGATE_TYPE,
                aggregate_id=aggregate_id,
                payload=payload,
            )
            session.add(event)
            await session.commit()

        self.event_ids.append(event.id)

        return event

    async def save_message(self, *, text: str) -> SavedMessage:
        telegram_id = _unique_telegram_id()
        data = TelegramMessageCreate(
            telegram_update_id=telegram_id,
            telegram_chat_id=telegram_id,
            telegram_message_id=telegram_id,
            text=text,
            message_date=datetime(2026, 11, 27, 9, 0, tzinfo=UTC),
            user=TelegramUserCreate(
                telegram_user_id=_unique_telegram_id(),
                first_name="Alice",
            ),
        )

        async with self.session_factory() as session:
            message = await SavedMessageService(session).save_incoming_message(data)

        assert message is not None

        self.message_ids.append(message.id)
        self.user_ids.append(message.user_id)

        return message

    async def knowledge_item_for(self, message_id: uuid.UUID) -> KnowledgeItem | None:
        async with self.session_factory() as session:
            return await session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == message_id)
            )

    async def count_knowledge_items(self, message_id: uuid.UUID) -> int:
        async with self.session_factory() as session:
            total = await session.scalar(
                select(func.count())
                .select_from(KnowledgeItem)
                .where(KnowledgeItem.source_id == message_id)
            )

        return int(total or 0)

    async def event_for(self, aggregate_id: uuid.UUID) -> OutboxEvent:
        async with self.session_factory() as session:
            event = await session.scalar(
                select(OutboxEvent).where(OutboxEvent.aggregate_id == aggregate_id)
            )

        assert event is not None

        return event

    async def extraction_events_for(self, item_id: uuid.UUID) -> list[OutboxEvent]:
        async with self.session_factory() as session:
            events = await session.scalars(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == EXTRACTION_REQUESTED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == item_id,
                )
            )

            return list(events.all())

    async def count_extraction_events(self) -> int:
        async with self.session_factory() as session:
            total = await session.scalar(
                select(func.count())
                .select_from(OutboxEvent)
                .where(OutboxEvent.event_type == EXTRACTION_REQUESTED_EVENT_TYPE)
            )

        return int(total or 0)

    async def get(self, event_id: uuid.UUID) -> OutboxEvent | None:
        async with self.session_factory() as session:
            return await session.get(OutboxEvent, event_id)

    async def cleanup(self) -> None:
        async with self.session_factory() as session:
            if self.event_ids:
                await session.execute(delete(OutboxEvent).where(OutboxEvent.id.in_(self.event_ids)))

            if self.message_ids:
                # Resolve derived knowledge-item ids and their extraction/chunk
                # set ids so all outbox events are removed before cascade delete.
                item_ids = list(
                    (
                        await session.scalars(
                            select(KnowledgeItem.id).where(
                                KnowledgeItem.source_id.in_(self.message_ids)
                            )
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
                aggregate_ids = [*item_ids, *extraction_ids, *chunk_set_ids, *embedding_set_ids]
                if aggregate_ids:
                    await session.execute(
                        delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
                    )
                if item_ids:
                    await session.execute(
                        delete(ContentExtraction).where(
                            ContentExtraction.knowledge_item_id.in_(item_ids)
                        )
                    )
                await session.execute(
                    delete(KnowledgeItem).where(KnowledgeItem.source_id.in_(self.message_ids))
                )
                await session.execute(
                    delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(self.message_ids))
                )
                await session.execute(
                    delete(SavedMessage).where(SavedMessage.id.in_(self.message_ids))
                )

            if self.user_ids:
                await session.execute(delete(User).where(User.id.in_(self.user_ids)))

            await session.commit()


@pytest_asyncio.fixture
async def handlers(engine: AsyncEngine) -> AsyncIterator[HandlerHarness]:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    harness = HandlerHarness(session_factory)

    try:
        yield harness
    finally:
        await harness.cleanup()


def _worker(
    harness: HandlerHarness,
    handlers: dict[str, Any],
    *,
    max_attempts: int = 1,
) -> OutboxWorker:
    return OutboxWorker(
        harness.session_factory,
        handlers=handlers,
        worker_id="handler-worker",
        batch_size=10,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=max_attempts,
        poll_interval=1.0,
    )


async def test_registry_registers_all_handlers(
    handlers: HandlerHarness,
) -> None:
    registry = _handlers(handlers)

    assert set(registry) == {
        MESSAGE_RECEIVED_EVENT_TYPE,
        SOURCE_FILE_RECEIVED_EVENT_TYPE,
        EXTRACTION_REQUESTED_EVENT_TYPE,
        CHUNKING_REQUESTED_EVENT_TYPE,
        CONTENT_CHUNKED_EVENT_TYPE,
        EMBEDDING_REQUESTED_EVENT_TYPE,
        EMBEDDINGS_COMPLETED_EVENT_TYPE,
    }
    assert callable(registry[MESSAGE_RECEIVED_EVENT_TYPE])
    assert callable(registry[EXTRACTION_REQUESTED_EVENT_TYPE])
    assert callable(registry[CHUNKING_REQUESTED_EVENT_TYPE])
    assert callable(registry[CONTENT_CHUNKED_EVENT_TYPE])
    assert callable(registry[EMBEDDING_REQUESTED_EVENT_TYPE])
    assert callable(registry[EMBEDDINGS_COMPLETED_EVENT_TYPE])


async def test_worker_processes_saved_message_and_creates_item(
    handlers: HandlerHarness,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=HANDLER_LOGGER)
    message = await handlers.save_message(text="remember the milk")
    event = await handlers.event_for(message.id)

    worker = _worker(handlers, _handlers(handlers))

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await handlers.get(event.id)
    item = await handlers.knowledge_item_for(message.id)

    assert processed >= 1
    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert stored.processed_at is not None
    assert stored.last_error is None

    assert item is not None
    normalized = normalize(message.text)
    assert item.content == normalized.content
    assert item.content_hash == normalized.content_hash
    assert await handlers.count_knowledge_items(message.id) == 1

    extraction_events = await handlers.extraction_events_for(item.id)
    assert len(extraction_events) == 1
    extraction_event = extraction_events[0]
    assert extraction_event.aggregate_type == KNOWLEDGE_ITEM_AGGREGATE_TYPE
    assert extraction_event.aggregate_id == item.id
    assert extraction_event.payload == {"knowledge_item_id": str(item.id)}
    assert extraction_event.status == OutboxEventStatus.PENDING

    # Scope the assertion to this message's own log records: a batch_size=10
    # worker may claim unrelated due events, so the total record count is not
    # a stable assertion.
    records = [
        record
        for record in caplog.records
        if record.name == HANDLER_LOGGER and str(message.id) in record.getMessage()
    ]

    assert len(records) == 1
    assert "Created knowledge item" in records[0].getMessage()


async def test_handler_invocation_is_idempotent(
    handlers: HandlerHarness,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=HANDLER_LOGGER)
    message = await handlers.save_message(text="only once")
    event = await handlers.event_for(message.id)
    handler = create_message_received_handler(handlers.session_factory)

    await handler(event)
    await handler(event)

    records = [record for record in caplog.records if record.name == HANDLER_LOGGER]
    stored = await handlers.get(event.id)
    assert len(records) == 2
    assert stored is not None
    # The handler must not mutate the event; the worker owns completion.
    assert stored.status == OutboxEventStatus.PENDING
    assert await handlers.count_knowledge_items(message.id) == 1

    item = await handlers.knowledge_item_for(message.id)
    assert item is not None
    assert len(await handlers.extraction_events_for(item.id)) == 1

    first, second = records[0].getMessage(), records[1].getMessage()
    assert "Created knowledge item" in first
    assert "already exists" in second


async def test_missing_saved_message_is_logged_and_completed(
    handlers: HandlerHarness,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger=HANDLER_LOGGER)
    message_id = uuid.uuid4()
    event = await handlers.create_event(
        aggregate_id=message_id,
        payload={"saved_message_id": str(message_id)},
    )

    worker = _worker(handlers, _handlers(handlers))

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await handlers.get(event.id)

    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert stored.last_error is None
    assert any(
        record.levelno == logging.WARNING and str(message_id) in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({}, id="missing"),
        pytest.param({"saved_message_id": 123}, id="non-string"),
        pytest.param({"saved_message_id": "not-a-uuid"}, id="invalid-uuid"),
    ],
)
async def test_malformed_payload_fails_event(
    handlers: HandlerHarness,
    payload: dict[str, Any],
) -> None:
    event = await handlers.create_event(
        aggregate_id=uuid.uuid4(),
        payload=payload,
    )

    worker = _worker(handlers, _handlers(handlers))

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await handlers.get(event.id)

    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.last_error is not None
    assert "saved_message_id" in stored.last_error


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(["not-a-dict"], id="list-payload"),
        pytest.param("not-a-dict", id="string-payload"),
    ],
)
async def test_non_object_payload_fails_event(
    handlers: HandlerHarness,
    payload: Any,
) -> None:
    event = await handlers.create_raw_event(
        aggregate_id=uuid.uuid4(),
        payload=payload,
    )

    worker = _worker(handlers, _handlers(handlers))

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await handlers.get(event.id)

    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.last_error is not None
    assert "non-object payload" in stored.last_error


async def test_payload_and_aggregate_mismatch_fails_event(
    handlers: HandlerHarness,
) -> None:
    message_id = uuid.uuid4()
    event = await handlers.create_event(
        aggregate_id=uuid.uuid4(),
        payload={"saved_message_id": str(message_id)},
    )

    worker = _worker(handlers, _handlers(handlers))

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await handlers.get(event.id)

    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.last_error is not None
    assert "does not match" in stored.last_error


async def test_handler_propagates_cancellation(
    handlers: HandlerHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message_id = uuid.uuid4()
    event = await handlers.create_event(
        aggregate_id=message_id,
        payload={"saved_message_id": str(message_id)},
    )

    async def cancelled(
        self: SavedMessageRepository,
        message_id: uuid.UUID,
    ) -> SavedMessage | None:
        raise asyncio.CancelledError

    monkeypatch.setattr(SavedMessageRepository, "get_by_id", cancelled)
    handler = create_message_received_handler(handlers.session_factory)

    with pytest.raises(asyncio.CancelledError):
        await handler(event)


async def test_empty_message_is_processed_without_item(
    handlers: HandlerHarness,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=HANDLER_LOGGER)
    message = await handlers.save_message(text="   ")
    event = await handlers.event_for(message.id)

    worker = _worker(handlers, _handlers(handlers))

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await handlers.get(event.id)

    assert processed >= 1
    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert await handlers.count_knowledge_items(message.id) == 0
    assert await handlers.count_extraction_events() == 0

    records = [
        record
        for record in caplog.records
        if record.name == HANDLER_LOGGER and str(message.id) in record.getMessage()
    ]

    assert any("empty content" in record.getMessage() for record in records)
    assert all(record.levelno != logging.WARNING for record in records)


async def test_handler_database_failure_marks_event_failed(
    handlers: HandlerHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = await handlers.save_message(text="remember the milk")
    event = await handlers.event_for(message.id)

    original_create = KnowledgeItemRepository.create_if_absent

    async def failing_create(self: KnowledgeItemRepository, **kwargs: Any) -> KnowledgeItem | None:
        await original_create(self, **kwargs)
        raise RuntimeError("knowledge insert failed")

    monkeypatch.setattr(KnowledgeItemRepository, "create_if_absent", failing_create)

    worker = _worker(
        handlers,
        _handlers(handlers),
        max_attempts=1,
    )

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await handlers.get(event.id)

    assert processed >= 1
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.last_error is not None
    assert "knowledge insert failed" in stored.last_error
    assert await handlers.count_knowledge_items(message.id) == 0
    assert await handlers.count_extraction_events() == 0


async def test_two_events_for_one_message_create_one_item(
    handlers: HandlerHarness,
) -> None:
    message = await handlers.save_message(text="twice")
    event = await handlers.event_for(message.id)
    second_event = await handlers.create_event(
        aggregate_id=message.id,
        payload={"saved_message_id": str(message.id)},
    )

    worker = _worker(handlers, _handlers(handlers))

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    first = await handlers.get(event.id)
    second = await handlers.get(second_event.id)

    assert processed >= 2
    assert first is not None
    assert first.status == OutboxEventStatus.PROCESSED
    assert second is not None
    assert second.status == OutboxEventStatus.PROCESSED
    assert await handlers.count_knowledge_items(message.id) == 1

    item = await handlers.knowledge_item_for(message.id)
    assert item is not None
    assert len(await handlers.extraction_events_for(item.id)) == 1
