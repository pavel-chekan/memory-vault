import asyncio
import hashlib
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from fakes.embeddings import FakeEmbeddingProvider
from memory_vault.content.embeddings import (
    EmbeddingPipelineConfig,
    EmbeddingProviderRejectedError,
    EmbeddingSpec,
    EmbeddingUnavailableError,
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
from memory_vault.services.content_embedding import (
    CHUNK_EMBEDDING_SET_AGGREGATE_TYPE,
    CONTENT_CHUNK_SET_AGGREGATE_TYPE,
    EMBEDDING_PAYLOAD_INVALID,
    EMBEDDING_REQUESTED_EVENT_TYPE,
    EMBEDDING_SPEC_MISMATCH,
    EMBEDDINGS_COMPLETED_EVENT_TYPE,
    ContentEmbeddingService,
    build_embedding_requested_payload,
    build_embeddings_completed_payload,
)
from memory_vault.services.outbox import OutboxService
from memory_vault.workers.embedding_requested import create_embedding_requested_handler
from memory_vault.workers.embeddings_completed import create_embeddings_completed_handler
from memory_vault.workers.outbox_worker import OutboxWorker

SessionFactory = async_sessionmaker[AsyncSession]
SPEC = EmbeddingSpec(provider="test", model="model-a", dimensions=3)


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ChunkSetFixture:
    user_id: uuid.UUID
    item_id: uuid.UUID
    extraction_id: uuid.UUID
    chunk_set_id: uuid.UUID
    chunk_ids: list[uuid.UUID]
    contents: list[str]


class EmbeddingHarness:
    def __init__(self, session_factory: SessionFactory) -> None:
        self.session_factory = session_factory
        self.user_ids: list[uuid.UUID] = []
        self.event_ids: list[uuid.UUID] = []
        self.chunk_set_ids: list[uuid.UUID] = []

    async def create_chunk_set(
        self,
        *,
        contents: list[str] | None = None,
        bad_hash: bool = False,
    ) -> ChunkSetFixture:
        contents = contents or ["alpha", "beta"]
        async with self.session_factory() as session:
            user = User(telegram_user_id=_unique_telegram_id(), first_name="Embedding")
            session.add(user)
            await session.flush()
            item = KnowledgeItem(
                user_id=user.id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=uuid.uuid4(),
                content="source content",
                content_hash=_hash("source content"),
            )
            session.add(item)
            await session.flush()
            joined = "\n\n".join(contents)
            extraction = ContentExtraction(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
                status=ExtractionStatus.SUCCESS,
                content=joined,
                content_hash=_hash(joined),
                extraction_metadata={},
            )
            session.add(extraction)
            await session.flush()
            chunk_set = ContentChunkSet(
                content_extraction_id=extraction.id,
                knowledge_item_id=item.id,
                strategy_name="recursive",
                strategy_version=1,
                tokenizer_name="whitespace",
                tokenizer_version=1,
                target_tokens=400,
                max_tokens=600,
                overlap_tokens=50,
                config_hash="c" * 64,
                chunk_count=len(contents),
                total_tokens=len(contents),
                source_content_hash=extraction.content_hash or _hash(""),
                source_title=None,
                source_metadata={},
            )
            session.add(chunk_set)
            await session.flush()
            chunk_ids: list[uuid.UUID] = []
            offset = 0
            for index, content in enumerate(contents):
                start = offset
                end = offset + len(content)
                offset = end + 2
                content_hash = "a" * 64 if bad_hash and index == 0 else _hash(content)
                chunk = ContentChunk(
                    chunk_set_id=chunk_set.id,
                    chunk_index=index,
                    content=content,
                    content_hash=content_hash,
                    token_count=1,
                    start_char=start,
                    end_char=end,
                    heading_path=[],
                    chunk_metadata={},
                )
                session.add(chunk)
                await session.flush()
                chunk_ids.append(chunk.id)
            await session.commit()
        self.user_ids.append(user.id)
        self.chunk_set_ids.append(chunk_set.id)
        return ChunkSetFixture(
            user_id=user.id,
            item_id=item.id,
            extraction_id=extraction.id,
            chunk_set_id=chunk_set.id,
            chunk_ids=chunk_ids,
            contents=contents,
        )

    async def create_event(
        self,
        *,
        event_type: str = EMBEDDING_REQUESTED_EVENT_TYPE,
        aggregate_type: str = CONTENT_CHUNK_SET_AGGREGATE_TYPE,
        aggregate_id: uuid.UUID,
        payload: dict[str, Any],
    ) -> OutboxEvent:
        async with self.session_factory() as session:
            event = await OutboxService(session).create_event(
                event_type=event_type,
                aggregate_type=aggregate_type,
                aggregate_id=aggregate_id,
                payload=payload,
            )
        self.event_ids.append(event.id)
        return event

    async def create_raw_event(
        self,
        *,
        event_type: str = EMBEDDING_REQUESTED_EVENT_TYPE,
        aggregate_id: uuid.UUID,
        payload: Any,
    ) -> OutboxEvent:
        async with self.session_factory() as session:
            event = OutboxEvent(
                event_type=event_type,
                aggregate_type=CONTENT_CHUNK_SET_AGGREGATE_TYPE,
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

    async def events_for(self, event_type: str, aggregate_id: uuid.UUID) -> list[OutboxEvent]:
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == event_type,
                    OutboxEvent.aggregate_id == aggregate_id,
                )
            )
            return list(rows.all())

    async def embedding_sets_for(self, chunk_set_id: uuid.UUID) -> list[ChunkEmbeddingSet]:
        async with self.session_factory() as session:
            return await ChunkEmbeddingSetRepository(session).list_by_chunk_set(chunk_set_id)

    async def embeddings_for(self, embedding_set_id: uuid.UUID) -> list[ChunkEmbedding]:
        async with self.session_factory() as session:
            return await ChunkEmbeddingRepository(session).list_for_set(embedding_set_id)

    async def cleanup(self) -> None:
        async with self.session_factory() as session:
            if self.event_ids:
                await session.execute(delete(OutboxEvent).where(OutboxEvent.id.in_(self.event_ids)))
            aggregate_ids = list(self.chunk_set_ids)
            if self.chunk_set_ids:
                embedding_set_ids = list(
                    (
                        await session.scalars(
                            select(ChunkEmbeddingSet.id).where(
                                ChunkEmbeddingSet.chunk_set_id.in_(self.chunk_set_ids)
                            )
                        )
                    ).all()
                )
                aggregate_ids.extend(embedding_set_ids)
                extraction_ids = list(
                    (
                        await session.scalars(
                            select(ContentChunkSet.content_extraction_id).where(
                                ContentChunkSet.id.in_(self.chunk_set_ids)
                            )
                        )
                    ).all()
                )
                aggregate_ids.extend(extraction_ids)
            if aggregate_ids:
                await session.execute(
                    delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
                )
            if self.user_ids:
                await session.execute(delete(User).where(User.id.in_(self.user_ids)))
            await session.commit()


@pytest_asyncio.fixture
async def embedding(engine: AsyncEngine) -> AsyncIterator[EmbeddingHarness]:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    harness = EmbeddingHarness(session_factory)
    try:
        yield harness
    finally:
        await harness.cleanup()


def _payload(
    fixture: ChunkSetFixture,
    *,
    spec: EmbeddingSpec = SPEC,
) -> dict[str, Any]:
    return build_embedding_requested_payload(
        chunk_set_id=fixture.chunk_set_id,
        content_extraction_id=fixture.extraction_id,
        knowledge_item_id=fixture.item_id,
        chunk_count=len(fixture.chunk_ids),
        spec=spec,
    )


def _worker(
    harness: EmbeddingHarness,
    provider: FakeEmbeddingProvider,
    *,
    config: EmbeddingPipelineConfig | None = None,
    max_attempts: int = 3,
    batch_size: int = 1,
    include_ack: bool = False,
) -> OutboxWorker:
    handlers: dict[str, Any] = {
        EMBEDDING_REQUESTED_EVENT_TYPE: create_embedding_requested_handler(
            harness.session_factory,
            provider=provider,
            config=config or EmbeddingPipelineConfig(max_retries=0),
        ),
    }
    if include_ack:
        handlers[EMBEDDINGS_COMPLETED_EVENT_TYPE] = create_embeddings_completed_handler()
    return OutboxWorker(
        harness.session_factory,
        handlers=handlers,
        worker_id="embedding-test-worker",
        batch_size=batch_size,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=max_attempts,
        poll_interval=1.0,
    )


async def test_worker_embeds_chunk_set_and_acks_completion(
    embedding: EmbeddingHarness,
) -> None:
    fixture = await embedding.create_chunk_set()
    event = await embedding.create_event(
        aggregate_id=fixture.chunk_set_id,
        payload=_payload(fixture),
    )
    provider = FakeEmbeddingProvider(SPEC)
    worker = _worker(embedding, provider, include_ack=True)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) == 1
    request_after = await embedding.get_event(event.id)
    assert request_after is not None
    assert request_after.status == OutboxEventStatus.PROCESSED
    assert request_after.last_error is None

    sets = await embedding.embedding_sets_for(fixture.chunk_set_id)
    assert len(sets) == 1
    embedding_set = sets[0]
    assert embedding_set.completed_at is not None
    assert embedding_set.provider == SPEC.provider
    assert embedding_set.model == SPEC.canonical_model
    assert embedding_set.dimensions == SPEC.dimensions
    assert embedding_set.spec_hash == SPEC.spec_hash

    rows = await embedding.embeddings_for(embedding_set.id)
    assert len(rows) == len(fixture.chunk_ids)
    assert {row.chunk_id for row in rows} == set(fixture.chunk_ids)
    assert all(len(row.embedding) == SPEC.dimensions for row in rows)
    assert all(call.purpose.value == "document" for call in provider.calls)

    completions = await embedding.events_for(
        EMBEDDINGS_COMPLETED_EVENT_TYPE,
        embedding_set.id,
    )
    assert len(completions) == 1
    completion = completions[0]
    assert completion.aggregate_type == CHUNK_EMBEDDING_SET_AGGREGATE_TYPE
    assert completion.status == OutboxEventStatus.PENDING
    assert completion.payload == build_embeddings_completed_payload(
        chunk_embedding_set_id=embedding_set.id,
        chunk_set_id=fixture.chunk_set_id,
        content_extraction_id=fixture.extraction_id,
        knowledge_item_id=fixture.item_id,
        chunk_count=len(fixture.chunk_ids),
        spec=SPEC,
    )

    assert await asyncio.wait_for(worker.run_once(), timeout=5) == 1
    completion_after = await embedding.get_event(completion.id)
    assert completion_after is not None
    assert completion_after.status == OutboxEventStatus.PROCESSED
    assert completion_after.last_error is None


async def test_malformed_payload_fails_terminally(
    embedding: EmbeddingHarness,
) -> None:
    fixture = await embedding.create_chunk_set()
    base = _payload(fixture)
    cases: list[tuple[str, Any]] = [
        ("non-object", None),
        ("missing", {}),
        ("invalid-chunk-set", {**base, "chunk_set_id": "bad"}),
        ("mismatched-chunk-set", {**base, "chunk_set_id": str(uuid.uuid4())}),
        ("invalid-extraction", {**base, "content_extraction_id": "bad"}),
        ("invalid-item", {**base, "knowledge_item_id": "bad"}),
        ("zero-chunks", {**base, "chunk_count": 0}),
        ("bool-chunks", {**base, "chunk_count": True}),
        ("empty-provider", {**base, "provider": ""}),
        ("empty-model", {**base, "model": ""}),
        ("zero-dimensions", {**base, "dimensions": 0}),
        ("bool-dimensions", {**base, "dimensions": True}),
        ("invalid-spec-hash", {**base, "spec_hash": "A" * 64}),
    ]
    for case, payload in cases:
        if case == "non-object":
            event = await embedding.create_raw_event(
                aggregate_id=fixture.chunk_set_id,
                payload=["bad"],
            )
        else:
            event = await embedding.create_event(
                aggregate_id=fixture.chunk_set_id,
                payload=payload,
            )
        provider = FakeEmbeddingProvider(SPEC)
        worker = _worker(embedding, provider)
        await asyncio.wait_for(worker.run_once(), timeout=5)
        stored = await embedding.get_event(event.id)
        assert stored is not None, case
        assert stored.status == OutboxEventStatus.FAILED, case
        assert stored.attempt_count == 1, case
        assert stored.last_error is not None and EMBEDDING_PAYLOAD_INVALID in stored.last_error, (
            case
        )
        assert provider.calls == [], case


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: {**p, "provider": "deterministic"},
        lambda p: {**p, "model": "other-model"},
        lambda p: {**p, "dimensions": 4},
        lambda p: {**p, "spec_hash": "b" * 64},
    ],
)
async def test_spec_mismatch_fails_terminally(
    embedding: EmbeddingHarness,
    mutate: Any,
) -> None:
    fixture = await embedding.create_chunk_set()
    payload = mutate(_payload(fixture))
    event = await embedding.create_event(
        aggregate_id=fixture.chunk_set_id,
        payload=payload,
    )
    provider = FakeEmbeddingProvider(SPEC)
    worker = _worker(embedding, provider)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await embedding.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert EMBEDDING_SPEC_MISMATCH in stored.last_error
    assert provider.calls == []


async def test_missing_chunk_set_is_warning_and_processed(
    embedding: EmbeddingHarness,
    caplog: pytest.LogCaptureFixture,
) -> None:
    chunk_set_id = uuid.uuid4()
    payload = build_embedding_requested_payload(
        chunk_set_id=chunk_set_id,
        content_extraction_id=uuid.uuid4(),
        knowledge_item_id=uuid.uuid4(),
        chunk_count=1,
        spec=SPEC,
    )
    event = await embedding.create_event(
        aggregate_id=chunk_set_id,
        payload=payload,
    )
    provider = FakeEmbeddingProvider(SPEC)
    worker = _worker(embedding, provider)

    with caplog.at_level(logging.WARNING, logger="memory_vault.workers.embedding_requested"):
        await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await embedding.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert stored.last_error is None
    assert provider.calls == []
    assert any(str(chunk_set_id) in record.getMessage() for record in caplog.records)


async def test_invalid_source_reference_fails_terminally(
    embedding: EmbeddingHarness,
) -> None:
    fixture = await embedding.create_chunk_set(bad_hash=True)
    event = await embedding.create_event(
        aggregate_id=fixture.chunk_set_id,
        payload=_payload(fixture),
    )
    provider = FakeEmbeddingProvider(SPEC)
    worker = _worker(embedding, provider)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await embedding.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert "EMBEDDING_SOURCE_INVALID" in stored.last_error
    assert provider.calls == []


async def test_retryable_error_is_retried_by_outbox_then_succeeds(
    embedding: EmbeddingHarness,
) -> None:
    fixture = await embedding.create_chunk_set(contents=["alpha"])
    event = await embedding.create_event(
        aggregate_id=fixture.chunk_set_id,
        payload=_payload(fixture),
    )
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[EmbeddingUnavailableError("down"), [[0.1, 0.2, 0.3]]],
    )
    worker = _worker(embedding, provider, max_attempts=3)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) == 1
    first = await embedding.get_event(event.id)
    assert first is not None
    assert first.status == OutboxEventStatus.PENDING
    assert first.attempt_count == 1
    assert first.last_error is not None
    assert "EMBEDDING_PROVIDER_UNAVAILABLE" in first.last_error

    await embedding.make_available(event.id)
    assert await asyncio.wait_for(worker.run_once(), timeout=5) == 1
    second = await embedding.get_event(event.id)
    assert second is not None
    assert second.status == OutboxEventStatus.PROCESSED
    assert second.attempt_count == 2
    assert second.last_error is None
    assert len(provider.calls) == 2
    assert len(await embedding.embedding_sets_for(fixture.chunk_set_id)) == 1


async def test_max_attempts_marks_event_failed(
    embedding: EmbeddingHarness,
) -> None:
    fixture = await embedding.create_chunk_set(contents=["alpha"])
    event = await embedding.create_event(
        aggregate_id=fixture.chunk_set_id,
        payload=_payload(fixture),
    )
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[
            EmbeddingUnavailableError("down"),
            EmbeddingUnavailableError("down"),
        ],
    )
    worker = _worker(embedding, provider, max_attempts=2)

    await asyncio.wait_for(worker.run_once(), timeout=5)
    await embedding.make_available(event.id)
    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await embedding.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 2
    assert stored.last_error is not None
    assert "EMBEDDING_PROVIDER_UNAVAILABLE" in stored.last_error


async def test_cancellation_propagates(
    embedding: EmbeddingHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = await embedding.create_chunk_set(contents=["alpha"])
    event = await embedding.create_event(
        aggregate_id=fixture.chunk_set_id,
        payload=_payload(fixture),
    )

    async def cancelled(self: ContentEmbeddingService, *args: Any, **kwargs: Any) -> Any:
        raise asyncio.CancelledError

    monkeypatch.setattr(ContentEmbeddingService, "embed_chunk_set", cancelled)
    provider = FakeEmbeddingProvider(SPEC)
    handler = create_embedding_requested_handler(embedding.session_factory, provider=provider)

    with pytest.raises(asyncio.CancelledError):
        await handler(event)

    assert await embedding.embedding_sets_for(fixture.chunk_set_id) == []


async def test_concurrent_duplicate_events_produce_one_completion(
    embedding: EmbeddingHarness,
) -> None:
    fixture = await embedding.create_chunk_set()
    payload = _payload(fixture)
    first_event = await embedding.create_event(
        aggregate_id=fixture.chunk_set_id,
        payload=payload,
    )
    second_event = await embedding.create_event(
        aggregate_id=fixture.chunk_set_id,
        payload=payload,
    )
    barrier = asyncio.Barrier(2)

    async def wait_barrier() -> None:
        await barrier.wait()

    provider = FakeEmbeddingProvider(SPEC, on_embed=wait_barrier)
    worker = _worker(
        embedding,
        provider,
        config=EmbeddingPipelineConfig(max_retries=0, max_concurrency=2),
        batch_size=2,
    )

    processed = await asyncio.wait_for(worker.run_once(), timeout=10)

    assert processed == 2
    first = await embedding.get_event(first_event.id)
    second = await embedding.get_event(second_event.id)
    assert first is not None and first.status == OutboxEventStatus.PROCESSED
    assert second is not None and second.status == OutboxEventStatus.PROCESSED
    sets = await embedding.embedding_sets_for(fixture.chunk_set_id)
    assert len(sets) == 1
    rows = await embedding.embeddings_for(sets[0].id)
    assert len(rows) == len(fixture.chunk_ids)
    assert len(await embedding.events_for(EMBEDDINGS_COMPLETED_EVENT_TYPE, sets[0].id)) == 1


async def test_shared_semaphore_limits_concurrent_provider_calls(
    embedding: EmbeddingHarness,
) -> None:
    first = await embedding.create_chunk_set(contents=["one"])
    second = await embedding.create_chunk_set(contents=["two"])
    await embedding.create_event(
        aggregate_id=first.chunk_set_id,
        payload=_payload(first),
    )
    await embedding.create_event(
        aggregate_id=second.chunk_set_id,
        payload=_payload(second),
    )
    provider = FakeEmbeddingProvider(SPEC, delay=0.1)
    worker = _worker(
        embedding,
        provider,
        config=EmbeddingPipelineConfig(max_retries=0, max_concurrency=1),
        batch_size=2,
    )

    processed = await asyncio.wait_for(worker.run_once(), timeout=10)

    assert processed == 2
    assert len(provider.calls) == 2
    assert provider.max_active_calls == 1


async def test_terminal_provider_error_marks_event_failed(
    embedding: EmbeddingHarness,
) -> None:
    fixture = await embedding.create_chunk_set(contents=["alpha"])
    event = await embedding.create_event(
        aggregate_id=fixture.chunk_set_id,
        payload=_payload(fixture),
    )
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[EmbeddingProviderRejectedError("rejected")],
    )
    worker = _worker(embedding, provider, max_attempts=3)

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await embedding.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.FAILED
    assert stored.attempt_count == 1
    assert stored.last_error is not None
    assert "EMBEDDING_PROVIDER_REJECTED" in stored.last_error


def _valid_ack_payload(
    embedding_set_id: uuid.UUID,
    chunk_set_id: uuid.UUID,
) -> dict[str, Any]:
    return build_embeddings_completed_payload(
        chunk_embedding_set_id=embedding_set_id,
        chunk_set_id=chunk_set_id,
        content_extraction_id=uuid.uuid4(),
        knowledge_item_id=uuid.uuid4(),
        chunk_count=2,
        spec=SPEC,
    )


async def test_ack_accepts_valid_payload(embedding: EmbeddingHarness) -> None:
    embedding_set_id = uuid.uuid4()
    event = await embedding.create_event(
        event_type=EMBEDDINGS_COMPLETED_EVENT_TYPE,
        aggregate_type=CHUNK_EMBEDDING_SET_AGGREGATE_TYPE,
        aggregate_id=embedding_set_id,
        payload=_valid_ack_payload(embedding_set_id, uuid.uuid4()),
    )
    worker = OutboxWorker(
        embedding.session_factory,
        handlers={EMBEDDINGS_COMPLETED_EVENT_TYPE: create_embeddings_completed_handler()},
        worker_id="ack-worker",
        batch_size=1,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=3,
        poll_interval=1.0,
    )

    await asyncio.wait_for(worker.run_once(), timeout=5)

    stored = await embedding.get_event(event.id)
    assert stored is not None
    assert stored.status == OutboxEventStatus.PROCESSED
    assert stored.last_error is None


async def test_ack_malformed_payload_fails_terminally(
    embedding: EmbeddingHarness,
) -> None:
    embedding_set_id = uuid.uuid4()
    base = _valid_ack_payload(embedding_set_id, uuid.uuid4())
    cases: list[tuple[str, Any]] = [
        ("non-object", None),
        ("missing", {}),
        ("invalid-set-id", {**base, "chunk_embedding_set_id": "bad"}),
        ("set-id-mismatch", {**base, "chunk_embedding_set_id": str(uuid.uuid4())}),
        ("invalid-chunk-set", {**base, "chunk_set_id": "bad"}),
        ("invalid-extraction", {**base, "content_extraction_id": "bad"}),
        ("invalid-item", {**base, "knowledge_item_id": "bad"}),
        ("zero-chunks", {**base, "chunk_count": 0}),
        ("bool-chunks", {**base, "chunk_count": True}),
        ("empty-provider", {**base, "provider": ""}),
        ("empty-model", {**base, "model": ""}),
        ("zero-dimensions", {**base, "dimensions": 0}),
        ("bool-dimensions", {**base, "dimensions": True}),
        ("invalid-spec-hash", {**base, "spec_hash": "g" * 64}),
    ]
    for case, payload in cases:
        if case == "non-object":
            event = await embedding.create_raw_event(
                event_type=EMBEDDINGS_COMPLETED_EVENT_TYPE,
                aggregate_id=embedding_set_id,
                payload=["bad"],
            )
        else:
            event = await embedding.create_event(
                event_type=EMBEDDINGS_COMPLETED_EVENT_TYPE,
                aggregate_type=CHUNK_EMBEDDING_SET_AGGREGATE_TYPE,
                aggregate_id=embedding_set_id,
                payload=payload,
            )
        worker = OutboxWorker(
            embedding.session_factory,
            handlers={EMBEDDINGS_COMPLETED_EVENT_TYPE: create_embeddings_completed_handler()},
            worker_id="ack-worker",
            batch_size=1,
            lease_duration_seconds=60,
            heartbeat_interval_seconds=0.05,
            max_attempts=3,
            poll_interval=1.0,
        )
        await asyncio.wait_for(worker.run_once(), timeout=5)
        stored = await embedding.get_event(event.id)
        assert stored is not None, case
        assert stored.status == OutboxEventStatus.FAILED, case
        assert stored.attempt_count == 1, case
        assert stored.last_error is not None and EMBEDDING_PAYLOAD_INVALID in stored.last_error, (
            case
        )
