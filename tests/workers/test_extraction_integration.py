"""End-to-end outbox tests: saved message -> knowledge item -> extraction.

These tests exercise the full path through the real worker and real database:

``SavedMessageService.save_incoming_message`` -> ``message.received`` ->
``KnowledgeItemService.create_from_saved_message`` (item + ``extraction.requested``)
-> ``OutboxWorker`` -> ``ContentExtractionService.extract_for_item``.

They complement ``test_handlers.py`` (message -> item) and
``test_extraction_handler.py`` (extraction event -> extraction) by wiring both
halves together and asserting the cross-slice invariants: idempotency,
additivity of extraction, terminal failure for unsupported sources, and a single
batch that contains both event types.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content import normalize
from memory_vault.content.extraction import ExtractionStatus, ExtractorType
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.saved_message import SavedMessage
from memory_vault.models.user import User
from memory_vault.repositories.content_extractions import ContentExtractionRepository
from memory_vault.schemas.messages import TelegramMessageCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.content_extraction import (
    EXTRACTION_REQUESTED_EVENT_TYPE,
    KNOWLEDGE_ITEM_AGGREGATE_TYPE,
    UNSUPPORTED_SOURCE_TYPE_CODE,
)
from memory_vault.services.outbox import OutboxService
from memory_vault.services.saved_messages import (
    MESSAGE_RECEIVED_EVENT_TYPE,
    SavedMessageService,
)
from memory_vault.workers.handlers import create_outbox_handlers
from memory_vault.workers.outbox_worker import OutboxWorker

SessionFactory = async_sessionmaker[AsyncSession]
CONTENT_EXTRACTED_EVENT_TYPE = "content.extracted"


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


class IntegrationHarness:
    """Real-database helper for the end-to-end extraction tests.

    Uses the ``engine`` fixture (``NullPool``) because the worker's heartbeat
    and the handler open sessions concurrently.

    Every created row is tracked by id so ``cleanup`` can delete exactly this
    test's rows, including rows derived from a saved message (the knowledge item
    and its outbox events), rather than truncating shared tables.
    """

    def __init__(self, session_factory: SessionFactory) -> None:
        self.session_factory = session_factory
        self.event_ids: list[uuid.UUID] = []
        self.message_ids: list[uuid.UUID] = []
        self.item_ids: list[uuid.UUID] = []
        self.user_ids: list[uuid.UUID] = []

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

    async def create_item(
        self,
        *,
        source_type: KnowledgeSourceType = KnowledgeSourceType.TELEGRAM_MESSAGE,
        content: str = "direct source content",
        title: str | None = None,
    ) -> KnowledgeItem:
        normalized = normalize(content)

        async with self.session_factory() as session:
            user = User(
                telegram_user_id=_unique_telegram_id(),
                first_name="Alice",
            )
            session.add(user)
            await session.flush()

            item = KnowledgeItem(
                user_id=user.id,
                source_type=source_type,
                source_id=uuid.uuid4(),
                title=title,
                content=normalized.content,
                content_hash=normalized.content_hash,
                status=KnowledgeItemStatus.PENDING,
            )
            session.add(item)
            await session.commit()

        self.user_ids.append(user.id)
        self.item_ids.append(item.id)

        return item

    async def create_event(
        self,
        *,
        item_id: uuid.UUID,
        payload: dict[str, Any] | None = None,
    ) -> OutboxEvent:
        if payload is None:
            payload = {"knowledge_item_id": str(item_id)}

        async with self.session_factory() as session:
            event = await OutboxService(session).create_event(
                event_type=EXTRACTION_REQUESTED_EVENT_TYPE,
                aggregate_type=KNOWLEDGE_ITEM_AGGREGATE_TYPE,
                aggregate_id=item_id,
                payload=payload,
            )

        self.event_ids.append(event.id)

        return event

    async def get_event(self, event_id: uuid.UUID) -> OutboxEvent | None:
        async with self.session_factory() as session:
            return await session.get(OutboxEvent, event_id)

    async def get_item(self, item_id: uuid.UUID) -> KnowledgeItem | None:
        async with self.session_factory() as session:
            return await session.get(KnowledgeItem, item_id)

    async def message_events_for(self, message_id: uuid.UUID) -> list[OutboxEvent]:
        async with self.session_factory() as session:
            result = await session.scalars(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == MESSAGE_RECEIVED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == message_id,
                )
            )

            return list(result.all())

    async def extraction_events_for(self, item_id: uuid.UUID) -> list[OutboxEvent]:
        async with self.session_factory() as session:
            result = await session.scalars(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == EXTRACTION_REQUESTED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == item_id,
                )
            )

            return list(result.all())

    async def count_events_for(self, item_id: uuid.UUID, event_type: str) -> int:
        async with self.session_factory() as session:
            total = await session.scalar(
                select(func.count())
                .select_from(OutboxEvent)
                .where(
                    OutboxEvent.aggregate_id == item_id,
                    OutboxEvent.event_type == event_type,
                )
            )

        return int(total or 0)

    async def knowledge_item_for(self, message_id: uuid.UUID) -> KnowledgeItem | None:
        async with self.session_factory() as session:
            return await session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == message_id)
            )

    async def count_items_for(self, message_id: uuid.UUID) -> int:
        async with self.session_factory() as session:
            total = await session.scalar(
                select(func.count())
                .select_from(KnowledgeItem)
                .where(KnowledgeItem.source_id == message_id)
            )

        return int(total or 0)

    async def extractions_for(self, item_id: uuid.UUID) -> list[ContentExtraction]:
        async with self.session_factory() as session:
            result = await session.scalars(
                select(ContentExtraction)
                .where(ContentExtraction.knowledge_item_id == item_id)
                .order_by(ContentExtraction.created_at, ContentExtraction.id)
            )

            return list(result.all())

    async def cleanup(self) -> None:
        async with self.session_factory() as session:
            if self.event_ids:
                await session.execute(delete(OutboxEvent).where(OutboxEvent.id.in_(self.event_ids)))

            item_ids = set(self.item_ids)

            if self.message_ids:
                # Resolve the derived knowledge-item ids so extraction rows and
                # extraction outbox events are deleted before the items.
                derived_item_ids = (
                    await session.scalars(
                        select(KnowledgeItem.id).where(
                            KnowledgeItem.source_id.in_(self.message_ids)
                        )
                    )
                ).all()
                item_ids.update(derived_item_ids)

            if item_ids:
                await session.execute(
                    delete(ContentExtraction).where(
                        ContentExtraction.knowledge_item_id.in_(item_ids)
                    )
                )
                await session.execute(
                    delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(item_ids))
                )
                await session.execute(delete(KnowledgeItem).where(KnowledgeItem.id.in_(item_ids)))

            if self.message_ids:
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
async def integration(engine: AsyncEngine) -> AsyncIterator[IntegrationHarness]:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    harness = IntegrationHarness(session_factory)

    try:
        yield harness
    finally:
        await harness.cleanup()


def _worker(
    harness: IntegrationHarness,
    *,
    worker_id: str = "integration-worker",
    batch_size: int = 10,
    max_attempts: int = 3,
) -> OutboxWorker:
    return OutboxWorker(
        harness.session_factory,
        handlers=create_outbox_handlers(harness.session_factory),
        worker_id=worker_id,
        batch_size=batch_size,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=max_attempts,
        poll_interval=1.0,
    )


async def _run_full_path(
    harness: IntegrationHarness,
    *,
    text: str,
) -> tuple[SavedMessage, KnowledgeItem]:
    """Drive a saved message through both worker passes and return its item."""
    worker = _worker(harness)
    message = await harness.save_message(text=text)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    message_events = await harness.message_events_for(message.id)
    assert len(message_events) == 1
    stored_message_event = await harness.get_event(message_events[0].id)
    assert stored_message_event is not None
    assert stored_message_event.status == OutboxEventStatus.PROCESSED

    item = await harness.knowledge_item_for(message.id)
    assert item is not None

    extraction_events = await harness.extraction_events_for(item.id)
    assert len(extraction_events) == 1
    assert extraction_events[0].status == OutboxEventStatus.PENDING

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored_extraction_event = await harness.get_event(extraction_events[0].id)
    assert stored_extraction_event is not None
    assert stored_extraction_event.status == OutboxEventStatus.PROCESSED

    return message, item


async def test_full_telegram_message_to_content_extraction_path(
    integration: IntegrationHarness,
) -> None:
    worker = _worker(integration)
    message = await integration.save_message(text="remember https://example.com/page.")

    first_pass = await asyncio.wait_for(worker.run_once(), timeout=5)

    message_events = await integration.message_events_for(message.id)

    assert first_pass >= 1
    assert len(message_events) == 1
    message_event = await integration.get_event(message_events[0].id)
    assert message_event is not None
    assert message_event.status == OutboxEventStatus.PROCESSED
    assert message_event.processed_at is not None
    assert message_event.last_error is None

    item = await integration.knowledge_item_for(message.id)
    assert item is not None
    assert await integration.count_items_for(message.id) == 1

    extraction_events = await integration.extraction_events_for(item.id)
    assert len(extraction_events) == 1
    extraction_event = extraction_events[0]
    assert extraction_event.aggregate_type == KNOWLEDGE_ITEM_AGGREGATE_TYPE
    assert extraction_event.aggregate_id == item.id
    assert extraction_event.status == OutboxEventStatus.PENDING
    # Exactly the item id: no content, title or byte payload leaks into the event.
    assert extraction_event.payload == {"knowledge_item_id": str(item.id)}

    item_content_before = item.content
    item_hash_before = item.content_hash
    item_status_before = item.status
    item_title_before = item.title
    assert item_title_before is None
    assert item_status_before == KnowledgeItemStatus.PENDING

    second_pass = await asyncio.wait_for(worker.run_once(), timeout=5)

    stored_event = await integration.get_event(extraction_event.id)

    assert second_pass >= 1
    assert stored_event is not None
    assert stored_event.status == OutboxEventStatus.PROCESSED
    assert stored_event.processed_at is not None
    assert stored_event.last_error is None

    rows = await integration.extractions_for(item.id)

    assert len(rows) == 1
    row = rows[0]
    normalized = normalize(message.text)
    assert row.status == ExtractionStatus.SUCCESS
    assert row.extractor_type == ExtractorType.TEXT
    assert row.extractor_version == 1
    assert row.content == normalized.content
    assert row.content_hash == normalized.content_hash
    assert row.extraction_metadata == {"links": ["https://example.com/page"]}
    assert row.title == item.title
    assert row.error_code is None
    assert row.error_message is None
    assert row.empty_reason is None

    item_after = await integration.get_item(item.id)

    assert item_after is not None
    assert item_after.content == item_content_before
    assert item_after.content_hash == item_hash_before
    assert item_after.status == item_status_before == KnowledgeItemStatus.PENDING

    # Extraction must not enqueue downstream work (decision 3A).
    assert await integration.count_events_for(item.id, CONTENT_EXTRACTED_EVENT_TYPE) == 0


async def test_duplicate_extraction_event_is_idempotent_end_to_end(
    integration: IntegrationHarness,
) -> None:
    message, item = await _run_full_path(integration, text="deduplicate https://example.com/dup")

    rows_before = await integration.extractions_for(item.id)
    assert len(rows_before) == 1
    original_row_id = rows_before[0].id

    duplicate_event = await integration.create_event(item_id=item.id)

    worker = _worker(integration)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    stored_duplicate = await integration.get_event(duplicate_event.id)

    assert processed >= 1
    assert stored_duplicate is not None
    assert stored_duplicate.status == OutboxEventStatus.PROCESSED
    assert stored_duplicate.processed_at is not None
    assert stored_duplicate.last_error is None

    rows_after = await integration.extractions_for(item.id)

    assert len(rows_after) == 1
    assert rows_after[0].id == original_row_id
    assert rows_after[0].status == ExtractionStatus.SUCCESS

    stored_item = await integration.get_item(item.id)

    assert stored_item is not None
    assert stored_item.content == item.content
    assert stored_item.content_hash == item.content_hash
    assert stored_item.status == KnowledgeItemStatus.PENDING


async def test_concurrent_extraction_events_produce_one_row(
    integration: IntegrationHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = await integration.create_item(content="race   text")
    first_event = await integration.create_event(item_id=item.id)
    second_event = await integration.create_event(item_id=item.id)

    barrier = asyncio.Barrier(2)
    original_create = ContentExtractionRepository.create_terminal_if_absent

    async def _raced_create(
        self: ContentExtractionRepository,
        **kwargs: Any,
    ) -> ContentExtraction | None:
        await barrier.wait()
        return await original_create(self, **kwargs)

    monkeypatch.setattr(
        ContentExtractionRepository,
        "create_terminal_if_absent",
        _raced_create,
    )

    worker_a = _worker(integration, worker_id="integration-worker-a", batch_size=1)
    worker_b = _worker(integration, worker_id="integration-worker-b", batch_size=1)

    processed = await asyncio.wait_for(
        asyncio.gather(worker_a.run_once(), worker_b.run_once()),
        timeout=15,
    )

    first = await integration.get_event(first_event.id)
    second = await integration.get_event(second_event.id)
    rows = await integration.extractions_for(item.id)

    assert processed == [1, 1]
    assert first is not None
    assert first.status == OutboxEventStatus.PROCESSED
    assert first.last_error is None
    assert second is not None
    assert second.status == OutboxEventStatus.PROCESSED
    assert second.last_error is None
    assert len(rows) == 1
    assert rows[0].status == ExtractionStatus.SUCCESS
    assert rows[0].content == normalize(item.content).content


async def test_worker_processes_both_event_types_in_one_batch(
    integration: IntegrationHarness,
) -> None:
    message = await integration.save_message(text="batch telegram https://example.com/telegram")
    direct_item = await integration.create_item(
        source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
        content="batch direct https://example.com/direct",
        title="Direct item",
    )
    direct_event = await integration.create_event(item_id=direct_item.id)

    worker = _worker(integration, batch_size=10)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    message_events = await integration.message_events_for(message.id)
    stored_message_event = await integration.get_event(message_events[0].id)
    stored_direct_event = await integration.get_event(direct_event.id)

    assert processed >= 2
    assert stored_message_event is not None
    assert stored_message_event.status == OutboxEventStatus.PROCESSED
    assert stored_direct_event is not None
    assert stored_direct_event.status == OutboxEventStatus.PROCESSED

    telegram_item = await integration.knowledge_item_for(message.id)
    assert telegram_item is not None

    direct_rows = await integration.extractions_for(direct_item.id)
    assert len(direct_rows) == 1
    assert direct_rows[0].status == ExtractionStatus.SUCCESS
    assert direct_rows[0].extractor_type == ExtractorType.TEXT
    assert direct_rows[0].extractor_version == 1
    assert direct_rows[0].title == "Direct item"

    # The extraction event enqueued while handling ``message.received`` was not
    # part of the claimed batch; it stays pending for a later pass.
    telegram_extraction_events = await integration.extraction_events_for(telegram_item.id)
    assert len(telegram_extraction_events) == 1
    assert telegram_extraction_events[0].status == OutboxEventStatus.PENDING


async def test_extraction_is_additive_for_multiple_sources(
    integration: IntegrationHarness,
) -> None:
    pdf_item = await integration.create_item(
        source_type=KnowledgeSourceType.PDF,
        content="opaque pdf payload",
        title="PDF item",
    )
    url_item = await integration.create_item(
        source_type=KnowledgeSourceType.URL,
        content="opaque url payload",
        title="URL item",
    )
    pdf_event = await integration.create_event(item_id=pdf_item.id)
    url_event = await integration.create_event(item_id=url_item.id)

    worker = _worker(integration)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert processed >= 2

    for item, event in ((pdf_item, pdf_event), (url_item, url_event)):
        stored_event = await integration.get_event(event.id)
        rows = await integration.extractions_for(item.id)
        stored_item = await integration.get_item(item.id)

        assert stored_event is not None
        assert stored_event.status == OutboxEventStatus.FAILED
        assert stored_event.attempt_count == 1
        assert stored_event.last_error is not None
        assert UNSUPPORTED_SOURCE_TYPE_CODE in stored_event.last_error
        assert stored_event.locked_by is None
        assert stored_event.lease_token is None
        assert stored_event.lease_expires_at is None

        assert len(rows) == 1
        row = rows[0]
        assert row.status == ExtractionStatus.FAILED
        assert row.extractor_type is None
        assert row.extractor_version is None
        assert row.error_code == UNSUPPORTED_SOURCE_TYPE_CODE
        assert row.error_message is not None
        assert item.source_type.value in row.error_message
        assert row.content is None
        assert row.content_hash is None
        assert row.title is None
        assert row.empty_reason is None

        assert stored_item is not None
        assert stored_item.content == item.content
        assert stored_item.content_hash == item.content_hash
        assert stored_item.title == item.title
        assert stored_item.status == KnowledgeItemStatus.PENDING
