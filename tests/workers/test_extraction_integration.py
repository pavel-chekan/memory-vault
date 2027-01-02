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
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from fakes.storage import FakeObjectStorage
from fakes.telegram import FakeTelegramFileDownloader
from memory_vault.content import normalize
from memory_vault.content.extraction import (
    ExtractionStatus,
    ExtractorType,
    RetryableExtractionError,
)
from memory_vault.content.extraction.web import (
    ExtractedHtml,
    FetchedPage,
    WebPageExtractor,
)
from memory_vault.content.extraction.web.errors import (
    WEB_CONNECT_ERROR,
    WEB_HOST_BLOCKED,
    WEB_USERINFO_NOT_ALLOWED,
)
from memory_vault.content.urls import url_source_id
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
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
from memory_vault.services import content_extraction as content_extraction_module
from memory_vault.services.content_chunking import (
    CHUNKING_REQUESTED_EVENT_TYPE,
    CONTENT_EXTRACTION_AGGREGATE_TYPE,
)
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


class _FakeFetcher:
    def __init__(self) -> None:
        self.urls: list[str] = []

    async def fetch(self, url: str) -> FetchedPage:
        self.urls.append(url)
        return FetchedPage(
            final_url=url,
            status_code=200,
            content_type="text/html",
            charset="utf-8",
            body=b"<html><body>fake</body></html>",
        )


class _FakeParser:
    def __init__(self) -> None:
        self.calls: list[tuple[bytes | str, str, str | None]] = []

    def extract(
        self,
        html: bytes | str,
        base_url: str,
        *,
        charset: str | None = None,
    ) -> ExtractedHtml:
        self.calls.append((html, base_url, charset))
        return ExtractedHtml(
            content="  Fake   page body ",
            title="Fake Page",
            metadata={"author": "Tester"},
        )


class _RetryingFetcher:
    def __init__(self) -> None:
        self.urls: list[str] = []

    async def fetch(self, url: str) -> FetchedPage:
        self.urls.append(url)
        if len(self.urls) == 1:
            raise RetryableExtractionError(WEB_CONNECT_ERROR, "later")
        return FetchedPage(
            final_url=url,
            status_code=200,
            content_type="text/html",
            charset="utf-8",
            body=b"<html><body>recovered</body></html>",
        )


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

    async def url_item_for(
        self,
        message: SavedMessage,
        canonical_url: str,
    ) -> KnowledgeItem | None:
        async with self.session_factory() as session:
            return await session.scalar(
                select(KnowledgeItem).where(
                    KnowledgeItem.user_id == message.user_id,
                    KnowledgeItem.source_type == KnowledgeSourceType.URL,
                    KnowledgeItem.source_id == url_source_id(message.user_id, canonical_url),
                )
            )

    async def make_available(self, event_id: uuid.UUID) -> None:
        """Skip the retry backoff so the next claim happens immediately."""
        async with self.session_factory() as session:
            await session.execute(
                update(OutboxEvent)
                .where(OutboxEvent.id == event_id)
                .values(available_at=func.now())
            )
            await session.commit()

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

            if self.user_ids:
                user_item_ids = (
                    await session.scalars(
                        select(KnowledgeItem.id).where(KnowledgeItem.user_id.in_(self.user_ids))
                    )
                ).all()
                item_ids.update(user_item_ids)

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
                aggregate_ids = [
                    *item_ids,
                    *extraction_ids,
                    *chunk_set_ids,
                    *embedding_set_ids,
                ]
                await session.execute(
                    delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
                )
                await session.execute(
                    delete(ContentExtraction).where(
                        ContentExtraction.knowledge_item_id.in_(item_ids)
                    )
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
        handlers=create_outbox_handlers(
            harness.session_factory,
            storage=FakeObjectStorage(),
            telegram_downloader=FakeTelegramFileDownloader(),
            max_object_bytes=20 * 1024 * 1024,
        ),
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

    # Extraction emits only the chunking trigger for new SUCCESS rows.
    assert await integration.count_events_for(item.id, CONTENT_EXTRACTED_EVENT_TYPE) == 0
    async with integration.session_factory() as session:
        trigger = await session.scalar(
            select(OutboxEvent).where(
                OutboxEvent.event_type == CHUNKING_REQUESTED_EVENT_TYPE,
                OutboxEvent.aggregate_id == row.id,
            )
        )
    assert trigger is not None
    assert trigger.aggregate_type == CONTENT_EXTRACTION_AGGREGATE_TYPE
    assert trigger.payload["content_extraction_id"] == str(row.id)
    assert trigger.payload["knowledge_item_id"] == str(item.id)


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
        source_type=KnowledgeSourceType.AUDIO,
        content="opaque audio payload",
        title="Audio item",
    )
    url_item = await integration.create_item(
        source_type=KnowledgeSourceType.URL,
        content="http://localhost/",
        title="URL item",
    )
    pdf_event = await integration.create_event(item_id=pdf_item.id)
    url_event = await integration.create_event(item_id=url_item.id)

    worker = _worker(integration)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert processed >= 2

    for item, event in ((pdf_item, pdf_event),):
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

    stored_url_event = await integration.get_event(url_event.id)
    stored_url_item = await integration.get_item(url_item.id)
    url_rows = await integration.extractions_for(url_item.id)

    assert stored_url_event is not None
    assert stored_url_event.status == OutboxEventStatus.FAILED
    assert stored_url_event.attempt_count == 1
    assert stored_url_event.last_error is not None
    assert WEB_HOST_BLOCKED in stored_url_event.last_error
    assert UNSUPPORTED_SOURCE_TYPE_CODE not in stored_url_event.last_error
    assert stored_url_event.locked_by is None
    assert stored_url_event.lease_token is None
    assert stored_url_event.lease_expires_at is None

    assert len(url_rows) == 1
    url_row = url_rows[0]
    assert url_row.status == ExtractionStatus.FAILED
    assert url_row.extractor_type == ExtractorType.WEB_PAGE
    assert url_row.extractor_version == 1
    assert url_row.error_code == WEB_HOST_BLOCKED
    assert url_row.error_message is not None
    assert url_row.content is None
    assert url_row.content_hash is None
    assert url_row.title is None
    assert url_row.empty_reason is None

    assert stored_url_item is not None
    assert stored_url_item.content == url_item.content == "http://localhost/"
    assert stored_url_item.content_hash == url_item.content_hash
    assert stored_url_item.title == url_item.title
    assert stored_url_item.status == KnowledgeItemStatus.PENDING


async def test_url_message_end_to_end_success(
    integration: IntegrationHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetcher = _FakeFetcher()
    parser = _FakeParser()
    monkeypatch.setitem(
        content_extraction_module._EXTRACTORS,
        KnowledgeSourceType.URL,
        WebPageExtractor(fetcher=fetcher, parser=parser),
    )
    canonical_url = "https://example.com/page"
    message = await integration.save_message(text=canonical_url)
    worker = _worker(integration)

    first_pass = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert first_pass >= 1

    message_events = await integration.message_events_for(message.id)
    assert len(message_events) == 1
    stored_message_event = await integration.get_event(message_events[0].id)
    assert stored_message_event is not None
    assert stored_message_event.status == OutboxEventStatus.PROCESSED

    item = await integration.url_item_for(message, canonical_url)
    assert item is not None
    assert item.user_id == message.user_id
    assert item.source_type == KnowledgeSourceType.URL
    assert item.source_id == url_source_id(message.user_id, canonical_url)
    assert item.content == canonical_url
    assert item.content_hash == normalize(canonical_url).content_hash
    assert item.title is None
    assert item.status == KnowledgeItemStatus.PENDING
    assert await integration.count_items_for(message.id) == 0

    extraction_events = await integration.extraction_events_for(item.id)
    assert len(extraction_events) == 1
    extraction_event = extraction_events[0]
    assert extraction_event.status == OutboxEventStatus.PENDING
    assert extraction_event.payload == {"knowledge_item_id": str(item.id)}

    content_before = item.content
    hash_before = item.content_hash
    status_before = item.status
    title_before = item.title

    second_pass = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert second_pass >= 1

    stored_event = await integration.get_event(extraction_event.id)
    assert stored_event is not None
    assert stored_event.status == OutboxEventStatus.PROCESSED
    assert stored_event.processed_at is not None
    assert stored_event.last_error is None

    rows = await integration.extractions_for(item.id)
    assert len(rows) == 1
    row = rows[0]
    normalized = normalize("  Fake   page body ")
    assert row.status == ExtractionStatus.SUCCESS
    assert row.extractor_type == ExtractorType.WEB_PAGE
    assert row.extractor_version == 1
    assert row.content == normalized.content
    assert row.content_hash == normalized.content_hash
    assert row.title == "Fake Page"
    assert row.extraction_metadata == {
        "author": "Tester",
        "final_url": canonical_url,
        "status_code": 200,
        "content_type": "text/html",
        "charset": "utf-8",
    }
    assert row.error_code is None
    assert row.error_message is None
    assert row.empty_reason is None

    assert fetcher.urls == [canonical_url]
    assert len(parser.calls) == 1
    seen_html, seen_base_url, seen_charset = parser.calls[0]
    assert seen_html == b"<html><body>fake</body></html>"
    assert seen_base_url == canonical_url
    assert seen_charset == "utf-8"

    item_after = await integration.get_item(item.id)
    assert item_after is not None
    assert item_after.content == content_before
    assert item_after.content_hash == hash_before
    assert item_after.title == title_before
    assert item_after.status == status_before == KnowledgeItemStatus.PENDING


async def test_url_message_end_to_end_terminal_failure(
    integration: IntegrationHarness,
) -> None:
    canonical_url = "http://localhost/"
    message = await integration.save_message(text=canonical_url)
    worker = _worker(integration, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    item = await integration.url_item_for(message, canonical_url)
    assert item is not None
    assert item.source_type == KnowledgeSourceType.URL

    extraction_events = await integration.extraction_events_for(item.id)
    assert len(extraction_events) == 1
    extraction_event = extraction_events[0]
    assert extraction_event.status == OutboxEventStatus.PENDING

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored_event = await integration.get_event(extraction_event.id)
    assert stored_event is not None
    assert stored_event.status == OutboxEventStatus.FAILED
    assert stored_event.attempt_count == 1
    assert stored_event.last_error is not None
    assert WEB_HOST_BLOCKED in stored_event.last_error
    assert stored_event.locked_by is None
    assert stored_event.lease_token is None
    assert stored_event.lease_expires_at is None

    rows = await integration.extractions_for(item.id)
    assert len(rows) == 1
    row = rows[0]
    assert row.status == ExtractionStatus.FAILED
    assert row.extractor_type == ExtractorType.WEB_PAGE
    assert row.extractor_version == 1
    assert row.error_code == WEB_HOST_BLOCKED
    assert row.content is None
    assert row.content_hash is None
    assert row.title is None
    assert row.empty_reason is None

    item_after = await integration.get_item(item.id)
    assert item_after is not None
    assert item_after.content == item.content
    assert item_after.content_hash == item.content_hash
    assert item_after.status == KnowledgeItemStatus.PENDING

    # A terminal failure must never be retried.
    second_pass = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert second_pass == 0


async def test_url_message_end_to_end_terminal_userinfo_failure(
    integration: IntegrationHarness,
) -> None:
    canonical_url = "http://user:pass@example.com/"
    message = await integration.save_message(text=canonical_url)
    worker = _worker(integration, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    item = await integration.url_item_for(message, canonical_url)
    assert item is not None
    assert item.source_type == KnowledgeSourceType.URL
    content_before = item.content
    hash_before = item.content_hash
    title_before = item.title
    status_before = item.status

    extraction_events = await integration.extraction_events_for(item.id)
    assert len(extraction_events) == 1
    extraction_event = extraction_events[0]
    assert extraction_event.status == OutboxEventStatus.PENDING

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored_event = await integration.get_event(extraction_event.id)
    assert stored_event is not None
    assert stored_event.status == OutboxEventStatus.FAILED
    assert stored_event.attempt_count == 1
    assert stored_event.last_error is not None
    assert WEB_USERINFO_NOT_ALLOWED in stored_event.last_error
    assert stored_event.locked_by is None
    assert stored_event.lease_token is None
    assert stored_event.lease_expires_at is None

    rows = await integration.extractions_for(item.id)
    assert len(rows) == 1
    row = rows[0]
    assert row.status == ExtractionStatus.FAILED
    assert row.extractor_type == ExtractorType.WEB_PAGE
    assert row.extractor_version == 1
    assert row.error_code == WEB_USERINFO_NOT_ALLOWED
    assert row.content is None
    assert row.content_hash is None
    assert row.title is None
    assert row.empty_reason is None

    item_after = await integration.get_item(item.id)
    assert item_after is not None
    assert item_after.content == content_before == canonical_url
    assert item_after.content_hash == hash_before
    assert item_after.title == title_before
    assert item_after.status == status_before == KnowledgeItemStatus.PENDING

    # A terminal failure must never be retried.
    second_pass = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert second_pass == 0


async def test_url_message_end_to_end_retryable_failure_then_success(
    integration: IntegrationHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetcher = _RetryingFetcher()
    parser = _FakeParser()
    monkeypatch.setitem(
        content_extraction_module._EXTRACTORS,
        KnowledgeSourceType.URL,
        WebPageExtractor(fetcher=fetcher, parser=parser),
    )
    canonical_url = "https://example.com/retry"
    message = await integration.save_message(text=canonical_url)
    worker = _worker(integration, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    item = await integration.url_item_for(message, canonical_url)
    assert item is not None

    extraction_events = await integration.extraction_events_for(item.id)
    assert len(extraction_events) == 1
    extraction_event = extraction_events[0]

    await asyncio.wait_for(worker.run_once(), timeout=5)

    first_event = await integration.get_event(extraction_event.id)
    assert first_event is not None
    assert first_event.status == OutboxEventStatus.PENDING
    assert first_event.attempt_count == 1
    assert first_event.last_error is not None
    assert WEB_CONNECT_ERROR in first_event.last_error

    rows_after_first = await integration.extractions_for(item.id)
    assert len(rows_after_first) == 1
    failed_row = rows_after_first[0]
    assert failed_row.status == ExtractionStatus.FAILED
    assert failed_row.extractor_type == ExtractorType.WEB_PAGE
    assert failed_row.extractor_version == 1
    assert failed_row.error_code == WEB_CONNECT_ERROR

    await integration.make_available(extraction_event.id)
    await asyncio.wait_for(worker.run_once(), timeout=5)

    second_event = await integration.get_event(extraction_event.id)
    assert second_event is not None
    assert second_event.status == OutboxEventStatus.PROCESSED
    assert second_event.last_error is None

    rows = await integration.extractions_for(item.id)
    assert len(rows) == 2
    assert {row.status for row in rows} == {
        ExtractionStatus.FAILED,
        ExtractionStatus.SUCCESS,
    }
    assert fetcher.urls == [canonical_url, canonical_url]
