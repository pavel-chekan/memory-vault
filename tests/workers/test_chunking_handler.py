import asyncio
import hashlib
import logging
import threading
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content.chunking import (
    CURRENT_CHUNKING_SPEC,
    ChunkingSpec,
    RetryableChunkingError,
)
from memory_vault.content.embeddings import (
    DEFAULT_EMBEDDING_SPEC,
    DeterministicEmbeddingProvider,
    EmbeddingPipelineConfig,
)
from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.chunk_embedding import ChunkEmbedding
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk import ContentChunk
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.user import User
from memory_vault.repositories.chunk_embeddings import (
    ChunkEmbeddingRepository,
    ChunkEmbeddingSetRepository,
)
from memory_vault.repositories.content_chunks import (
    ContentChunkRepository,
    ContentChunkSetRepository,
)
from memory_vault.services.content_chunking import (
    CHUNKING_MEMORY,
    CHUNKING_PAYLOAD_INVALID,
    CHUNKING_REQUESTED_EVENT_TYPE,
    CHUNKING_SOURCE_INVALID,
    CHUNKING_SOURCE_METADATA_INVALID,
    CHUNKING_SOURCE_NOT_SUCCESS,
    CHUNKING_SPEC_MISMATCH,
    CHUNKING_SPEC_UNSUPPORTED,
    CONTENT_CHUNKED_EVENT_TYPE,
    CONTENT_EXTRACTION_AGGREGATE_TYPE,
    ContentChunkingService,
    build_chunking_requested_payload,
)
from memory_vault.services.content_embedding import (
    EMBEDDING_REQUESTED_EVENT_TYPE,
    EMBEDDINGS_COMPLETED_EVENT_TYPE,
    build_embedding_requested_payload,
)
from memory_vault.services.outbox import OutboxService
from memory_vault.workers.chunking_requested import (
    create_chunking_requested_handler,
)
from memory_vault.workers.content_chunked import create_content_chunked_handler
from memory_vault.workers.embedding_requested import create_embedding_requested_handler
from memory_vault.workers.embeddings_completed import create_embeddings_completed_handler
from memory_vault.workers.outbox_worker import OutboxWorker

SessionFactory = async_sessionmaker[AsyncSession]


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class ChunkingHarness:
    def __init__(self, session_factory: SessionFactory) -> None:
        self.session_factory = session_factory
        self.user_ids: list[uuid.UUID] = []
        self.event_ids: list[uuid.UUID] = []

    async def create_extraction(
        self,
        *,
        extractor_type: ExtractorType = ExtractorType.TEXT,
        content: str | None = "alpha beta\n\ngamma delta",
        title: str | None = "Extraction title",
        metadata: dict[str, Any] | None = None,
        status: ExtractionStatus = ExtractionStatus.SUCCESS,
        content_hash: str | None = None,
    ) -> tuple[ContentExtraction, KnowledgeItem]:
        if metadata is None:
            metadata = {}
        async with self.session_factory() as session:
            user = User(telegram_user_id=_unique_telegram_id(), first_name="Worker")
            session.add(user)
            await session.flush()
            source_type = (
                KnowledgeSourceType.PDF
                if extractor_type is ExtractorType.PDF
                else KnowledgeSourceType.TELEGRAM_MESSAGE
            )
            item = KnowledgeItem(
                user_id=user.id,
                source_type=source_type,
                source_id=uuid.uuid4(),
                content="source content",
                content_hash=_hash("source content"),
            )
            session.add(item)
            await session.flush()
            if status is ExtractionStatus.SUCCESS:
                assert content is not None
                extraction = ContentExtraction(
                    knowledge_item_id=item.id,
                    extractor_type=extractor_type,
                    extractor_version=1,
                    status=status,
                    title=title,
                    content=content,
                    content_hash=content_hash if content_hash is not None else _hash(content),
                    extraction_metadata=metadata,
                )
            elif status is ExtractionStatus.EMPTY:
                extraction = ContentExtraction(
                    knowledge_item_id=item.id,
                    extractor_type=extractor_type,
                    extractor_version=1,
                    status=status,
                    extraction_metadata=metadata,
                    empty_reason="EMPTY_TEXT",
                )
            else:
                extraction = ContentExtraction(
                    knowledge_item_id=item.id,
                    extractor_type=extractor_type,
                    extractor_version=1,
                    status=status,
                    extraction_metadata=metadata,
                    error_code="FAILED",
                )
            session.add(extraction)
            await session.commit()
            await session.refresh(user)
            await session.refresh(item)
            await session.refresh(extraction)
        self.user_ids.append(user.id)
        return extraction, item

    async def create_event(
        self,
        *,
        event_type: str = CHUNKING_REQUESTED_EVENT_TYPE,
        aggregate_id: uuid.UUID,
        payload: dict[str, Any],
    ) -> OutboxEvent:
        async with self.session_factory() as session:
            event = await OutboxService(session).create_event(
                event_type=event_type,
                aggregate_type=(
                    CONTENT_EXTRACTION_AGGREGATE_TYPE
                    if event_type == CHUNKING_REQUESTED_EVENT_TYPE
                    else "content_chunk_set"
                ),
                aggregate_id=aggregate_id,
                payload=payload,
            )
        self.event_ids.append(event.id)
        return event

    async def create_raw_event(
        self,
        *,
        event_type: str,
        aggregate_id: uuid.UUID,
        payload: Any,
    ) -> OutboxEvent:
        async with self.session_factory() as session:
            event = OutboxEvent(
                event_type=event_type,
                aggregate_type="content_extraction",
                aggregate_id=aggregate_id,
                payload=payload,
            )
            session.add(event)
            await session.commit()
        self.event_ids.append(event.id)
        return event

    async def get_event(self, event_id: uuid.UUID) -> OutboxEvent | None:
        async with self.session_factory() as session:
            return await session.get(OutboxEvent, event_id)

    async def make_available(self, event_id: uuid.UUID) -> None:
        async with self.session_factory() as session:
            await session.execute(
                update(OutboxEvent)
                .where(OutboxEvent.id == event_id)
                .values(available_at=func.now())
            )
            await session.commit()

    async def sets_for(self, extraction_id: uuid.UUID) -> list[ContentChunkSet]:
        async with self.session_factory() as session:
            return await ContentChunkSetRepository(session).list_by_extraction(extraction_id)

    async def chunks_for(self, chunk_set_id: uuid.UUID) -> list[ContentChunk]:
        async with self.session_factory() as session:
            return await ContentChunkRepository(session).list_for_set(chunk_set_id)

    async def embedding_sets_for(
        self,
        chunk_set_id: uuid.UUID,
    ) -> list[ChunkEmbeddingSet]:
        async with self.session_factory() as session:
            return await ChunkEmbeddingSetRepository(session).list_by_chunk_set(chunk_set_id)

    async def embeddings_for(self, embedding_set_id: uuid.UUID) -> list[ChunkEmbedding]:
        async with self.session_factory() as session:
            return await ChunkEmbeddingRepository(session).list_for_set(embedding_set_id)

    async def events_for(
        self,
        event_type: str,
        aggregate_id: uuid.UUID | None = None,
    ) -> list[OutboxEvent]:
        async with self.session_factory() as session:
            stmt = select(OutboxEvent).where(OutboxEvent.event_type == event_type)
            if aggregate_id is not None:
                stmt = stmt.where(OutboxEvent.aggregate_id == aggregate_id)
            rows = await session.scalars(stmt)
            return list(rows.all())

    async def cleanup(self) -> None:
        async with self.session_factory() as session:
            if self.event_ids:
                await session.execute(delete(OutboxEvent).where(OutboxEvent.id.in_(self.event_ids)))
            aggregate_ids: list[uuid.UUID] = []
            if self.user_ids:
                item_ids = list(
                    (
                        await session.scalars(
                            select(KnowledgeItem.id).where(KnowledgeItem.user_id.in_(self.user_ids))
                        )
                    ).all()
                )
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
                    aggregate_ids.extend(item_ids)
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
            if self.user_ids:
                await session.execute(delete(User).where(User.id.in_(self.user_ids)))
            await session.commit()


@pytest_asyncio.fixture
async def chunking(engine: AsyncEngine) -> AsyncIterator[ChunkingHarness]:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    harness = ChunkingHarness(session_factory)
    try:
        yield harness
    finally:
        await harness.cleanup()


def _worker(
    harness: ChunkingHarness,
    *,
    include_ack: bool = False,
    max_attempts: int = 3,
    batch_size: int = 1,
) -> OutboxWorker:
    handlers = {
        CHUNKING_REQUESTED_EVENT_TYPE: create_chunking_requested_handler(
            harness.session_factory,
            embedding_spec=DEFAULT_EMBEDDING_SPEC,
        )
    }
    if include_ack:
        handlers[CONTENT_CHUNKED_EVENT_TYPE] = create_content_chunked_handler()
        handlers[EMBEDDING_REQUESTED_EVENT_TYPE] = create_embedding_requested_handler(
            harness.session_factory,
            provider=DeterministicEmbeddingProvider(DEFAULT_EMBEDDING_SPEC),
            config=EmbeddingPipelineConfig(max_retries=0),
        )
        handlers[EMBEDDINGS_COMPLETED_EVENT_TYPE] = create_embeddings_completed_handler()
    return OutboxWorker(
        harness.session_factory,
        handlers=handlers,
        worker_id="chunking-test-worker",
        batch_size=batch_size,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=max_attempts,
        poll_interval=1.0,
    )


def _valid_payload(
    extraction: ContentExtraction,
    *,
    spec: ChunkingSpec = CURRENT_CHUNKING_SPEC,
) -> dict[str, Any]:
    return build_chunking_requested_payload(
        content_extraction_id=extraction.id,
        knowledge_item_id=extraction.knowledge_item_id,
        spec=spec,
    )


def _valid_ack_payload(
    chunk_set_id: uuid.UUID,
    extraction_id: uuid.UUID,
    knowledge_item_id: uuid.UUID,
) -> dict[str, Any]:
    return {
        "chunk_set_id": str(chunk_set_id),
        "content_extraction_id": str(extraction_id),
        "knowledge_item_id": str(knowledge_item_id),
        "chunk_count": 2,
        "total_tokens": 10,
        "strategy_name": "recursive",
        "strategy_version": 1,
        "tokenizer_name": "whitespace",
        "tokenizer_version": 1,
        "config_hash": CURRENT_CHUNKING_SPEC.config_hash,
    }


async def test_worker_processes_chunking_then_completion_ack(
    chunking: ChunkingHarness,
) -> None:
    extraction, item = await chunking.create_extraction(
        content="# H\n\nalpha beta\n\ngamma delta",
        metadata={"links": ["https://example.com"]},
    )
    event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=_valid_payload(extraction),
    )
    worker = _worker(chunking, include_ack=True, batch_size=2)

    processed = await asyncio.wait_for(worker.run_once(), timeout=5)

    assert processed == 1
    request_after = await chunking.get_event(event.id)
    assert request_after is not None
    assert request_after.status == OutboxEventStatus.PROCESSED
    assert request_after.processed_at is not None
    assert request_after.last_error is None

    sets = await chunking.sets_for(extraction.id)
    assert len(sets) == 1
    chunk_set = sets[0]
    assert chunk_set.knowledge_item_id == item.id
    assert chunk_set.config_hash == CURRENT_CHUNKING_SPEC.config_hash
    assert chunk_set.source_metadata == {"links": ["https://example.com"]}
    chunks = await chunking.chunks_for(chunk_set.id)
    assert len(chunks) == chunk_set.chunk_count
    assert chunks[0].heading_path == [{"level": 1, "text": "H"}]

    completion_events = await chunking.events_for(
        CONTENT_CHUNKED_EVENT_TYPE,
        chunk_set.id,
    )
    assert len(completion_events) == 1
    completion = completion_events[0]
    assert completion.status == OutboxEventStatus.PENDING
    assert completion.payload["chunk_set_id"] == str(chunk_set.id)
    assert completion.payload["chunk_count"] == chunk_set.chunk_count

    embedding_events = await chunking.events_for(
        EMBEDDING_REQUESTED_EVENT_TYPE,
        chunk_set.id,
    )
    assert len(embedding_events) == 1
    embedding_event = embedding_events[0]
    assert embedding_event.aggregate_type == "content_chunk_set"
    assert embedding_event.status == OutboxEventStatus.PENDING
    assert embedding_event.payload == build_embedding_requested_payload(
        chunk_set_id=chunk_set.id,
        content_extraction_id=extraction.id,
        knowledge_item_id=item.id,
        chunk_count=chunk_set.chunk_count,
        spec=DEFAULT_EMBEDDING_SPEC,
    )

    processed_ack = await asyncio.wait_for(worker.run_once(), timeout=5)
    assert processed_ack == 2
    ack_after = await chunking.get_event(completion.id)
    assert ack_after is not None
    assert ack_after.status == OutboxEventStatus.PROCESSED
    assert ack_after.last_error is None
    embedding_event_after = await chunking.get_event(embedding_event.id)
    assert embedding_event_after is not None
    assert embedding_event_after.status == OutboxEventStatus.PROCESSED
    assert len(await chunking.sets_for(extraction.id)) == 1

    embedding_sets = await chunking.embedding_sets_for(chunk_set.id)
    assert len(embedding_sets) == 1
    assert embedding_sets[0].completed_at is not None
    assert len(await chunking.embeddings_for(embedding_sets[0].id)) == chunk_set.chunk_count
    embedding_completions = await chunking.events_for(
        EMBEDDINGS_COMPLETED_EVENT_TYPE,
        embedding_sets[0].id,
    )
    assert len(embedding_completions) == 1
    assert await asyncio.wait_for(worker.run_once(), timeout=5) == 1
    embedding_completion_after = await chunking.get_event(embedding_completions[0].id)
    assert embedding_completion_after is not None
    assert embedding_completion_after.status == OutboxEventStatus.PROCESSED


@pytest.mark.parametrize(
    ("case", "mutate"),
    [
        ("non-object", None),
        ("missing", lambda p, e: {}),
        ("invalid-extraction-id", lambda p, e: {**p, "content_extraction_id": "bad"}),
        ("non-string-extraction-id", lambda p, e: {**p, "content_extraction_id": 1}),
        (
            "aggregate-mismatch",
            lambda p, e: {**p, "content_extraction_id": str(uuid.uuid4())},
        ),
        ("invalid-knowledge-id", lambda p, e: {**p, "knowledge_item_id": "bad"}),
        ("empty-strategy", lambda p, e: {**p, "strategy_name": ""}),
        ("zero-strategy-version", lambda p, e: {**p, "strategy_version": 0}),
        ("bool-strategy-version", lambda p, e: {**p, "strategy_version": True}),
        ("empty-tokenizer", lambda p, e: {**p, "tokenizer_name": ""}),
        ("zero-tokenizer-version", lambda p, e: {**p, "tokenizer_version": 0}),
        ("invalid-config-hash", lambda p, e: {**p, "config_hash": "A" * 64}),
        ("short-config-hash", lambda p, e: {**p, "config_hash": "a" * 63}),
    ],
)
async def test_malformed_payloads_fail_terminally(
    chunking: ChunkingHarness,
    case: str,
    mutate: Any,
) -> None:
    extraction, _item = await chunking.create_extraction()
    payload = _valid_payload(extraction)
    if case == "non-object":
        event = await chunking.create_raw_event(
            event_type=CHUNKING_REQUESTED_EVENT_TYPE,
            aggregate_id=extraction.id,
            payload=["not-a-dict"],
        )
    else:
        event = await chunking.create_event(
            aggregate_id=extraction.id,
            payload=mutate(payload, None),
        )
    worker = _worker(chunking)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await chunking.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert CHUNKING_PAYLOAD_INVALID in stored.last_error
    assert await chunking.sets_for(extraction.id) == []
    assert await chunking.events_for(CONTENT_CHUNKED_EVENT_TYPE) == []


@pytest.mark.parametrize(
    ("mutate", "expected_code"),
    [
        (lambda p: {**p, "strategy_name": "unknown"}, CHUNKING_SPEC_UNSUPPORTED),
        (lambda p: {**p, "strategy_version": 2}, CHUNKING_SPEC_UNSUPPORTED),
        (lambda p: {**p, "tokenizer_name": "other"}, CHUNKING_SPEC_MISMATCH),
        (lambda p: {**p, "tokenizer_version": 2}, CHUNKING_SPEC_MISMATCH),
        (lambda p: {**p, "config_hash": "0" * 64}, CHUNKING_SPEC_MISMATCH),
    ],
)
async def test_unsupported_and_mismatched_spec_fail_terminally(
    chunking: ChunkingHarness,
    mutate: Any,
    expected_code: str,
) -> None:
    extraction, _item = await chunking.create_extraction()
    event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=mutate(_valid_payload(extraction)),
    )
    worker = _worker(chunking)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await chunking.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert expected_code in stored.last_error
    assert await chunking.sets_for(extraction.id) == []


async def test_missing_extraction_is_logged_and_completed(
    chunking: ChunkingHarness,
    caplog: pytest.LogCaptureFixture,
) -> None:
    extraction_id = uuid.uuid4()
    payload = build_chunking_requested_payload(
        content_extraction_id=extraction_id,
        knowledge_item_id=uuid.uuid4(),
    )
    event = await chunking.create_event(aggregate_id=extraction_id, payload=payload)
    worker = _worker(chunking)

    with caplog.at_level(logging.WARNING, logger="memory_vault.workers.chunking_requested"):
        await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await chunking.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert stored.last_error is None
    assert any(
        record.levelno == logging.WARNING and str(extraction_id) in record.getMessage()
        for record in caplog.records
    )
    assert await chunking.events_for(CONTENT_CHUNKED_EVENT_TYPE) == []


@pytest.mark.parametrize("status", [ExtractionStatus.EMPTY, ExtractionStatus.FAILED])
async def test_non_success_extraction_fails_terminally(
    chunking: ChunkingHarness,
    status: ExtractionStatus,
) -> None:
    extraction, _item = await chunking.create_extraction(status=status)
    event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=_valid_payload(extraction),
    )
    worker = _worker(chunking)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await chunking.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert CHUNKING_SOURCE_NOT_SUCCESS in stored.last_error
    assert await chunking.sets_for(extraction.id) == []


async def test_invalid_pdf_metadata_fails_terminally(
    chunking: ChunkingHarness,
) -> None:
    extraction, _item = await chunking.create_extraction(
        extractor_type=ExtractorType.PDF,
        metadata={"pages": []},
    )
    event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=_valid_payload(extraction),
    )
    worker = _worker(chunking)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await chunking.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert CHUNKING_SOURCE_METADATA_INVALID in stored.last_error
    assert await chunking.sets_for(extraction.id) == []


async def test_retryable_failure_returns_to_pending_then_succeeds(
    chunking: ChunkingHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, _item = await chunking.create_extraction()
    event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=_valid_payload(extraction),
    )
    original = ContentChunkingService._compute_chunks
    calls = 0

    def flaky(snapshot: Any, spec: ChunkingSpec) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RetryableChunkingError(CHUNKING_MEMORY, "later")
        return original(snapshot, spec)

    monkeypatch.setattr(ContentChunkingService, "_compute_chunks", staticmethod(flaky))
    worker = _worker(chunking, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    first = await chunking.get_event(event.id)
    assert first is not None
    assert first.status == OutboxEventStatus.PENDING
    assert first.attempt_count == 1
    assert first.last_error is not None
    assert CHUNKING_MEMORY in first.last_error
    assert await chunking.sets_for(extraction.id) == []

    await chunking.make_available(event.id)
    await asyncio.wait_for(worker.run_once(), timeout=5)

    second = await chunking.get_event(event.id)
    assert second is not None
    assert second.status == OutboxEventStatus.PROCESSED
    assert second.last_error is None
    assert calls == 2
    assert len(await chunking.sets_for(extraction.id)) == 1


async def test_retryable_failure_exhausts_max_attempts(
    chunking: ChunkingHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, _item = await chunking.create_extraction()
    event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=_valid_payload(extraction),
    )

    def always_fail(snapshot: Any, spec: ChunkingSpec) -> Any:
        raise RetryableChunkingError(CHUNKING_MEMORY, "later")

    monkeypatch.setattr(
        ContentChunkingService,
        "_compute_chunks",
        staticmethod(always_fail),
    )
    worker = _worker(chunking, max_attempts=2)

    await asyncio.wait_for(worker.run_once(), timeout=5)
    first = await chunking.get_event(event.id)
    assert first is not None
    assert first.status == OutboxEventStatus.PENDING
    assert first.attempt_count == 1

    await chunking.make_available(event.id)
    await asyncio.wait_for(worker.run_once(), timeout=5)
    second = await chunking.get_event(event.id)
    assert second is not None
    assert second.status == OutboxEventStatus.FAILED
    assert second.attempt_count == 2
    assert second.last_error is not None
    assert CHUNKING_MEMORY in second.last_error
    assert await chunking.sets_for(extraction.id) == []


async def test_handler_propagates_cancellation(
    chunking: ChunkingHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, _item = await chunking.create_extraction()
    event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=_valid_payload(extraction),
    )

    async def cancelled(self: ContentChunkingService, *args: Any, **kwargs: Any) -> Any:
        raise asyncio.CancelledError

    monkeypatch.setattr(ContentChunkingService, "chunk_extraction", cancelled)
    handler = create_chunking_requested_handler(chunking.session_factory)

    with pytest.raises(asyncio.CancelledError):
        await handler(event)

    assert await chunking.sets_for(extraction.id) == []
    assert await chunking.events_for(CONTENT_CHUNKED_EVENT_TYPE) == []


async def test_concurrent_duplicate_events_create_one_set(
    chunking: ChunkingHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, _item = await chunking.create_extraction()
    payload = _valid_payload(extraction)
    first_event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=payload,
    )
    second_event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=payload,
    )
    barrier = threading.Barrier(2)
    original = ContentChunkingService._compute_chunks

    def synchronized(snapshot: Any, spec: ChunkingSpec) -> Any:
        barrier.wait(timeout=5)
        return original(snapshot, spec)

    monkeypatch.setattr(
        ContentChunkingService,
        "_compute_chunks",
        staticmethod(synchronized),
    )
    worker = _worker(chunking, batch_size=2)

    processed = await asyncio.wait_for(worker.run_once(), timeout=10)

    assert processed == 2
    stored_first = await chunking.get_event(first_event.id)
    stored_second = await chunking.get_event(second_event.id)
    assert stored_first is not None and stored_first.status == OutboxEventStatus.PROCESSED
    assert stored_second is not None and stored_second.status == OutboxEventStatus.PROCESSED
    sets = await chunking.sets_for(extraction.id)
    assert len(sets) == 1
    completions = await chunking.events_for(CONTENT_CHUNKED_EVENT_TYPE, sets[0].id)
    assert len(completions) == 1


@pytest.mark.parametrize(
    ("case", "mutate"),
    [
        ("non-object", None),
        ("missing", lambda p, e: {}),
        ("invalid-set-id", lambda p, e: {**p, "chunk_set_id": "bad"}),
        ("set-id-mismatch", lambda p, e: {**p, "chunk_set_id": str(uuid.uuid4())}),
        ("invalid-extraction", lambda p, e: {**p, "content_extraction_id": "bad"}),
        ("invalid-item", lambda p, e: {**p, "knowledge_item_id": "bad"}),
        ("zero-chunks", lambda p, e: {**p, "chunk_count": 0}),
        ("bool-chunks", lambda p, e: {**p, "chunk_count": True}),
        ("negative-tokens", lambda p, e: {**p, "total_tokens": -1}),
        ("bool-tokens", lambda p, e: {**p, "total_tokens": False}),
        ("empty-strategy", lambda p, e: {**p, "strategy_name": ""}),
        ("zero-strategy-version", lambda p, e: {**p, "strategy_version": 0}),
        ("empty-tokenizer", lambda p, e: {**p, "tokenizer_name": ""}),
        ("zero-tokenizer-version", lambda p, e: {**p, "tokenizer_version": 0}),
        ("invalid-config-hash", lambda p, e: {**p, "config_hash": "a" * 63}),
    ],
)
async def test_ack_malformed_payload_fails_terminally(
    chunking: ChunkingHarness,
    case: str,
    mutate: Any,
) -> None:
    chunk_set_id = uuid.uuid4()
    payload = _valid_ack_payload(chunk_set_id, uuid.uuid4(), uuid.uuid4())
    if case == "non-object":
        event = await chunking.create_raw_event(
            event_type=CONTENT_CHUNKED_EVENT_TYPE,
            aggregate_id=chunk_set_id,
            payload=["bad"],
        )
    else:
        event = await chunking.create_event(
            event_type=CONTENT_CHUNKED_EVENT_TYPE,
            aggregate_id=chunk_set_id,
            payload=mutate(payload, None),
        )
    worker = OutboxWorker(
        chunking.session_factory,
        handlers={CONTENT_CHUNKED_EVENT_TYPE: create_content_chunked_handler()},
        worker_id="ack-worker",
        batch_size=1,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=3,
        poll_interval=1.0,
    )

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await chunking.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert CHUNKING_PAYLOAD_INVALID in stored.last_error


async def test_ack_valid_payload_processes(
    chunking: ChunkingHarness,
    caplog: pytest.LogCaptureFixture,
) -> None:
    chunk_set_id = uuid.uuid4()
    event = await chunking.create_event(
        event_type=CONTENT_CHUNKED_EVENT_TYPE,
        aggregate_id=chunk_set_id,
        payload=_valid_ack_payload(chunk_set_id, uuid.uuid4(), uuid.uuid4()),
    )
    worker = OutboxWorker(
        chunking.session_factory,
        handlers={CONTENT_CHUNKED_EVENT_TYPE: create_content_chunked_handler()},
        worker_id="ack-worker",
        batch_size=1,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=3,
        poll_interval=1.0,
    )

    with caplog.at_level(logging.INFO, logger="memory_vault.workers.content_chunked"):
        await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await chunking.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert any(str(chunk_set_id) in record.getMessage() for record in caplog.records)


async def test_ack_accepts_zero_total_tokens(
    chunking: ChunkingHarness,
) -> None:
    chunk_set_id = uuid.uuid4()
    payload = {
        **_valid_ack_payload(chunk_set_id, uuid.uuid4(), uuid.uuid4()),
        "total_tokens": 0,
    }
    event = await chunking.create_event(
        event_type=CONTENT_CHUNKED_EVENT_TYPE,
        aggregate_id=chunk_set_id,
        payload=payload,
    )
    worker = OutboxWorker(
        chunking.session_factory,
        handlers={CONTENT_CHUNKED_EVENT_TYPE: create_content_chunked_handler()},
        worker_id="ack-worker",
        batch_size=1,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=3,
        poll_interval=1.0,
    )

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await chunking.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert stored.last_error is None


async def test_tokenless_success_extraction_chunks_and_acks_with_zero_tokens(
    chunking: ChunkingHarness,
) -> None:
    extraction, item = await chunking.create_extraction(content="\u00a0\u00a0")
    event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=_valid_payload(extraction),
    )
    worker = _worker(chunking, include_ack=True, batch_size=2)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) == 1
    request_after = await chunking.get_event(event.id)
    assert request_after is not None
    assert request_after.status == OutboxEventStatus.PROCESSED
    sets = await chunking.sets_for(extraction.id)
    assert len(sets) == 1
    chunk_set = sets[0]
    assert chunk_set.knowledge_item_id == item.id
    assert chunk_set.chunk_count == 1
    assert chunk_set.total_tokens == 0
    chunks = await chunking.chunks_for(chunk_set.id)
    assert len(chunks) == 1
    assert chunks[0].token_count == 0
    assert chunks[0].content == "\u00a0\u00a0"

    completions = await chunking.events_for(CONTENT_CHUNKED_EVENT_TYPE, chunk_set.id)
    assert len(completions) == 1
    completion = completions[0]
    assert completion.status == OutboxEventStatus.PENDING
    assert completion.payload["total_tokens"] == 0
    assert completion.payload["chunk_count"] == 1

    assert await asyncio.wait_for(worker.run_once(), timeout=5) == 2
    completion_after = await chunking.get_event(completion.id)
    assert completion_after is not None
    assert completion_after.status == OutboxEventStatus.PROCESSED
    assert completion_after.last_error is None
    embedding_events = await chunking.events_for(
        EMBEDDING_REQUESTED_EVENT_TYPE,
        chunk_set.id,
    )
    assert len(embedding_events) == 1
    assert embedding_events[0].status == OutboxEventStatus.PROCESSED
    embedding_sets = await chunking.embedding_sets_for(chunk_set.id)
    assert len(embedding_sets) == 1
    assert len(await chunking.embeddings_for(embedding_sets[0].id)) == 1


@pytest.mark.parametrize("bad_hash", ["A" * 64, "0" * 64])
async def test_invalid_source_content_hash_fails_terminally(
    chunking: ChunkingHarness,
    bad_hash: str,
) -> None:
    extraction, _item = await chunking.create_extraction(
        content="alpha beta",
        content_hash=bad_hash,
    )
    event = await chunking.create_event(
        aggregate_id=extraction.id,
        payload=_valid_payload(extraction),
    )
    worker = _worker(chunking)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await chunking.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert CHUNKING_SOURCE_INVALID in stored.last_error
    assert await chunking.sets_for(extraction.id) == []
    assert await chunking.events_for(CONTENT_CHUNKED_EVENT_TYPE) == []
