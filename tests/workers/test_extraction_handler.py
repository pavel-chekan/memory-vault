import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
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
    TerminalExtractionError,
    TextExtractor,
)
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.user import User
from memory_vault.services.content_extraction import (
    EXTRACTION_REQUESTED_EVENT_TYPE,
    KNOWLEDGE_ITEM_AGGREGATE_TYPE,
)
from memory_vault.services.outbox import OutboxService
from memory_vault.workers.extraction_requested import create_extraction_requested_handler
from memory_vault.workers.handlers import create_outbox_handlers
from memory_vault.workers.outbox_worker import OutboxWorker

SessionFactory = async_sessionmaker[AsyncSession]
HANDLER_LOGGER = "memory_vault.workers.extraction_requested"
MAX_OBJECT_BYTES = 20 * 1024 * 1024


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


class ExtractionHarness:
    """Real-database helper for the extraction handler tests.

    Uses a ``NullPool`` engine (the ``engine`` fixture) because the worker's
    heartbeat and the handler open sessions concurrently.
    """

    def __init__(self, session_factory: SessionFactory) -> None:
        self.session_factory = session_factory
        self.event_ids: list[uuid.UUID] = []
        self.item_ids: list[uuid.UUID] = []
        self.user_ids: list[uuid.UUID] = []

    async def create_item(
        self,
        *,
        content: str = "hello world",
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
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=uuid.uuid4(),
                title=title,
                content=normalized.content,
                content_hash=normalized.content_hash,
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
        aggregate_id: uuid.UUID | None = None,
    ) -> OutboxEvent:
        if payload is None:
            payload = {"knowledge_item_id": str(item_id)}

        async with self.session_factory() as session:
            event = await OutboxService(session).create_event(
                event_type=EXTRACTION_REQUESTED_EVENT_TYPE,
                aggregate_type=KNOWLEDGE_ITEM_AGGREGATE_TYPE,
                aggregate_id=aggregate_id if aggregate_id is not None else item_id,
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
                event_type=EXTRACTION_REQUESTED_EVENT_TYPE,
                aggregate_type=KNOWLEDGE_ITEM_AGGREGATE_TYPE,
                aggregate_id=aggregate_id,
                payload=payload,
            )
            session.add(event)
            await session.commit()

        self.event_ids.append(event.id)

        return event

    async def get(self, event_id: uuid.UUID) -> OutboxEvent | None:
        async with self.session_factory() as session:
            return await session.get(OutboxEvent, event_id)

    async def get_item(self, item_id: uuid.UUID) -> KnowledgeItem | None:
        async with self.session_factory() as session:
            return await session.get(KnowledgeItem, item_id)

    async def extractions_for(self, item_id: uuid.UUID) -> list[ContentExtraction]:
        async with self.session_factory() as session:
            result = await session.scalars(
                select(ContentExtraction)
                .where(ContentExtraction.knowledge_item_id == item_id)
                .order_by(ContentExtraction.created_at, ContentExtraction.id)
            )

            return list(result.all())

    async def count_extractions(self, item_id: uuid.UUID) -> int:
        async with self.session_factory() as session:
            total = await session.scalar(
                select(func.count())
                .select_from(ContentExtraction)
                .where(ContentExtraction.knowledge_item_id == item_id)
            )

        return int(total or 0)

    async def make_available(self, event_id: uuid.UUID) -> None:
        """Skip the retry backoff so the next claim happens immediately."""
        async with self.session_factory() as session:
            await session.execute(
                update(OutboxEvent)
                .where(OutboxEvent.id == event_id)
                .values(available_at=func.now())
            )
            await session.commit()

    async def cleanup(self) -> None:
        async with self.session_factory() as session:
            if self.event_ids:
                await session.execute(delete(OutboxEvent).where(OutboxEvent.id.in_(self.event_ids)))

            if self.item_ids:
                extraction_ids = list(
                    (
                        await session.scalars(
                            select(ContentExtraction.id).where(
                                ContentExtraction.knowledge_item_id.in_(self.item_ids)
                            )
                        )
                    ).all()
                )
                chunk_set_ids = list(
                    (
                        await session.scalars(
                            select(ContentChunkSet.id).where(
                                ContentChunkSet.knowledge_item_id.in_(self.item_ids)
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
                    *self.item_ids,
                    *extraction_ids,
                    *chunk_set_ids,
                    *embedding_set_ids,
                ]
                await session.execute(
                    delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
                )
                await session.execute(
                    delete(ContentExtraction).where(
                        ContentExtraction.knowledge_item_id.in_(self.item_ids)
                    )
                )
                await session.execute(
                    delete(KnowledgeItem).where(KnowledgeItem.id.in_(self.item_ids))
                )

            if self.user_ids:
                await session.execute(delete(User).where(User.id.in_(self.user_ids)))

            await session.commit()


@pytest_asyncio.fixture
async def extraction(engine: AsyncEngine) -> AsyncIterator[ExtractionHarness]:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    harness = ExtractionHarness(session_factory)

    try:
        yield harness
    finally:
        await harness.cleanup()


def _worker(
    harness: ExtractionHarness,
    *,
    max_attempts: int = 3,
    batch_size: int = 10,
) -> OutboxWorker:
    return OutboxWorker(
        harness.session_factory,
        handlers=create_outbox_handlers(
            harness.session_factory,
            storage=FakeObjectStorage(),
            telegram_downloader=FakeTelegramFileDownloader(),
            max_object_bytes=MAX_OBJECT_BYTES,
        ),
        worker_id="extraction-worker",
        batch_size=batch_size,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=max_attempts,
        poll_interval=1.0,
    )


async def test_handler_persists_success_for_existing_item(
    extraction: ExtractionHarness,
) -> None:
    item = await extraction.create_item(content="remember the milk")
    event = await extraction.create_event(item_id=item.id)
    handler = create_extraction_requested_handler(extraction.session_factory)

    await handler(event)

    rows = await extraction.extractions_for(item.id)

    assert len(rows) == 1
    assert rows[0].status == ExtractionStatus.SUCCESS
    assert rows[0].extractor_type == ExtractorType.TEXT
    assert rows[0].extractor_version == 1
    assert rows[0].content == normalize(item.content).content
    assert rows[0].content_hash == normalize(item.content).content_hash

    stored = await extraction.get(event.id)

    assert stored is not None
    # The handler validates and extracts only; the worker owns completion.
    assert stored.status == OutboxEventStatus.PENDING
    assert stored.attempt_count == 0
    assert stored.lease_token is None
    assert stored.last_error is None


async def test_worker_processes_extraction_event(
    extraction: ExtractionHarness,
) -> None:
    item = await extraction.create_item(content="worker extraction")
    event = await extraction.create_event(item_id=item.id)

    before = await extraction.get_item(item.id)

    assert before is not None
    content_before = before.content
    hash_before = before.content_hash
    status_before = before.status

    worker = _worker(extraction)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await extraction.get(event.id)
    rows = await extraction.extractions_for(item.id)
    after = await extraction.get_item(item.id)

    assert processed >= 1
    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert stored.processed_at is not None
    assert stored.last_error is None

    assert len(rows) == 1
    assert rows[0].status == ExtractionStatus.SUCCESS

    # Extraction is additive: the source item is never mutated.
    assert after is not None
    assert after.content == content_before
    assert after.content_hash == hash_before
    assert after.status == status_before == KnowledgeItemStatus.PENDING


async def test_redelivery_persists_one_terminal_row(
    extraction: ExtractionHarness,
) -> None:
    item = await extraction.create_item(content="delivered twice")
    first_event = await extraction.create_event(item_id=item.id)
    second_event = await extraction.create_event(item_id=item.id)

    worker = _worker(extraction)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    first = await extraction.get(first_event.id)
    second = await extraction.get(second_event.id)
    rows = await extraction.extractions_for(item.id)

    assert processed >= 2
    assert first is not None
    assert first.status == OutboxEventStatus.PROCESSED
    assert second is not None
    assert second.status == OutboxEventStatus.PROCESSED
    assert len(rows) == 1
    assert rows[0].status == ExtractionStatus.SUCCESS


async def test_terminal_extraction_failure_marks_event_failed_once(
    extraction: ExtractionHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = await extraction.create_item(content="terminal")
    event = await extraction.create_event(item_id=item.id)

    async def terminal(self: TextExtractor, source: Any) -> Any:
        raise TerminalExtractionError("TEST_TERMINAL", "boom")

    monkeypatch.setattr(TextExtractor, "extract", terminal)

    worker = _worker(extraction, max_attempts=3)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await extraction.get(event.id)
    rows = await extraction.extractions_for(item.id)

    assert processed == 1
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert "TEST_TERMINAL" in stored.last_error
    assert stored.locked_by is None
    assert stored.lease_token is None
    assert stored.lease_expires_at is None

    assert len(rows) == 1
    assert rows[0].status == ExtractionStatus.FAILED
    assert rows[0].error_code == "TEST_TERMINAL"

    # A terminal failure must never be retried.
    second = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert second == 0


async def test_retryable_extraction_failure_is_retried(
    extraction: ExtractionHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = await extraction.create_item(content="retry me")
    event = await extraction.create_event(item_id=item.id)

    original_extract = TextExtractor.extract
    calls = 0

    async def flaky(self: TextExtractor, source: Any) -> Any:
        nonlocal calls

        calls += 1

        if calls == 1:
            raise RetryableExtractionError("TEST_RETRY", "later")

        return await original_extract(self, source)

    monkeypatch.setattr(TextExtractor, "extract", flaky)

    worker = _worker(extraction, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    first = await extraction.get(event.id)
    rows_after_first = await extraction.extractions_for(item.id)

    assert first is not None
    assert first.status == OutboxEventStatus.PENDING
    assert first.attempt_count == 1
    assert first.last_error is not None
    assert "TEST_RETRY" in first.last_error
    assert len(rows_after_first) == 1
    assert rows_after_first[0].status == ExtractionStatus.FAILED

    await extraction.make_available(event.id)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    second = await extraction.get(event.id)
    rows = await extraction.extractions_for(item.id)
    statuses = {row.status for row in rows}

    assert calls == 2
    assert second is not None
    assert second.status == OutboxEventStatus.PROCESSED
    assert len(rows) == 2
    assert statuses == {ExtractionStatus.FAILED, ExtractionStatus.SUCCESS}


async def test_unexpected_extraction_exception_is_retried(
    extraction: ExtractionHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = await extraction.create_item(content="unexpected")
    event = await extraction.create_event(item_id=item.id)

    async def boom(self: TextExtractor, source: Any) -> Any:
        raise RuntimeError("extractor exploded")

    monkeypatch.setattr(TextExtractor, "extract", boom)

    worker = _worker(extraction, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await extraction.get(event.id)

    assert stored is not None
    assert stored.status == OutboxEventStatus.PENDING
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert "extractor exploded" in stored.last_error
    assert await extraction.count_extractions(item.id) == 0


@pytest.mark.parametrize(
    "case",
    ["missing", "non-string", "invalid-uuid", "mismatch", "non-object"],
)
async def test_malformed_payload_fails_event_without_extraction(
    extraction: ExtractionHarness,
    case: str,
) -> None:
    item = await extraction.create_item(content="malformed")
    other_id = uuid.uuid4()

    if case == "missing":
        payload: Any = {}
        event = await extraction.create_event(item_id=item.id, payload=payload)
    elif case == "non-string":
        payload = {"knowledge_item_id": 123}
        event = await extraction.create_event(item_id=item.id, payload=payload)
    elif case == "invalid-uuid":
        payload = {"knowledge_item_id": "not-a-uuid"}
        event = await extraction.create_event(item_id=item.id, payload=payload)
    elif case == "mismatch":
        payload = {"knowledge_item_id": str(other_id)}
        event = await extraction.create_event(item_id=item.id, payload=payload)
    else:
        payload = ["not-a-dict"]
        event = await extraction.create_raw_event(aggregate_id=item.id, payload=payload)

    worker = _worker(extraction, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await extraction.get(event.id)

    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert await extraction.count_extractions(item.id) == 0
    assert await extraction.count_extractions(other_id) == 0


async def test_missing_item_is_logged_and_completed(
    extraction: ExtractionHarness,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger=HANDLER_LOGGER)
    missing_id = uuid.uuid4()
    event = await extraction.create_event(item_id=missing_id)

    worker = _worker(extraction)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await extraction.get(event.id)

    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert stored.last_error is None
    assert await extraction.count_extractions(missing_id) == 0
    assert any(
        record.levelno == logging.WARNING and str(missing_id) in record.getMessage()
        for record in caplog.records
    )


async def test_handler_propagates_cancellation(
    extraction: ExtractionHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = await extraction.create_item(content="cancel me")
    event = await extraction.create_event(item_id=item.id)

    async def cancelled(self: TextExtractor, source: Any) -> Any:
        raise asyncio.CancelledError

    monkeypatch.setattr(TextExtractor, "extract", cancelled)

    handler = create_extraction_requested_handler(extraction.session_factory)

    with pytest.raises(asyncio.CancelledError):
        await handler(event)

    assert await extraction.count_extractions(item.id) == 0


async def test_empty_extraction_is_persisted_as_empty(
    extraction: ExtractionHarness,
) -> None:
    item = await extraction.create_item(content="")
    event = await extraction.create_event(item_id=item.id)

    worker = _worker(extraction)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await extraction.get(event.id)
    rows = await extraction.extractions_for(item.id)

    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED

    assert len(rows) == 1
    assert rows[0].status == ExtractionStatus.EMPTY
    assert rows[0].empty_reason == "EMPTY_TEXT"
    assert rows[0].content is None
    assert rows[0].content_hash is None
