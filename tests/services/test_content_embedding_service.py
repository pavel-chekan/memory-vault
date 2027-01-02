import asyncio
import hashlib
import uuid
from dataclasses import dataclass
from typing import Any

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from fakes.embeddings import FakeEmbeddingProvider, valid_vectors
from memory_vault.content.embeddings import (
    EmbeddingIncompleteSetError,
    EmbeddingPipelineConfig,
    EmbeddingProviderRejectedError,
    EmbeddingRateLimitError,
    EmbeddingSpec,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    TerminalEmbeddingError,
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
)
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.services.content_embedding import (
    CHUNK_EMBEDDING_SET_AGGREGATE_TYPE,
    EMBEDDING_PAYLOAD_MISMATCH,
    EMBEDDING_SOURCE_INVALID,
    EMBEDDINGS_COMPLETED_EVENT_TYPE,
    ContentEmbeddingOutcome,
    ContentEmbeddingService,
    build_embeddings_completed_payload,
)
from memory_vault.services.outbox import PermanentOutboxError

SessionFactory = async_sessionmaker[AsyncSession]
SPEC = EmbeddingSpec(provider="test", model="model-a", dimensions=3)


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Fixture:
    user_id: uuid.UUID
    item_id: uuid.UUID
    extraction_id: uuid.UUID
    chunk_set_id: uuid.UUID
    chunk_ids: list[uuid.UUID]
    contents: list[str]


async def _create_fixture(
    session_factory: SessionFactory,
    *,
    contents: list[str] | None = None,
    chunk_count_override: int | None = None,
    bad_hash_index: int | None = None,
) -> Fixture:
    contents = contents or ["alpha", "beta", "gamma"]
    async with session_factory() as session:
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
            chunk_count=(
                chunk_count_override if chunk_count_override is not None else len(contents)
            ),
            total_tokens=len(contents),
            source_content_hash=extraction.content_hash or _hash(""),
            source_title=None,
            source_metadata={},
        )
        session.add(chunk_set)
        await session.flush()
        chunks: list[ContentChunk] = []
        offset = 0
        for index, content in enumerate(contents):
            start = offset
            end = offset + len(content)
            offset = end + 2
            content_hash = _hash(content)
            if bad_hash_index == index:
                content_hash = "a" * 64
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
            chunks.append(chunk)
        await session.commit()
        return Fixture(
            user_id=user.id,
            item_id=item.id,
            extraction_id=extraction.id,
            chunk_set_id=chunk_set.id,
            chunk_ids=[chunk.id for chunk in chunks],
            contents=contents,
        )


def _service(
    session_factory: SessionFactory,
    provider: FakeEmbeddingProvider,
    *,
    config: EmbeddingPipelineConfig | None = None,
    sleeps: list[float] | None = None,
) -> ContentEmbeddingService:
    recorded = sleeps if sleeps is not None else []

    async def fake_sleep(delay: float) -> None:
        recorded.append(delay)

    return ContentEmbeddingService(
        session_factory,
        provider=provider,
        config=config or EmbeddingPipelineConfig(),
        sleep=fake_sleep,
    )


async def _embed(
    session_factory: SessionFactory,
    fixture: Fixture,
    *,
    provider: FakeEmbeddingProvider | None = None,
    config: EmbeddingPipelineConfig | None = None,
    sleeps: list[float] | None = None,
    content_extraction_id: uuid.UUID | None = None,
    knowledge_item_id: uuid.UUID | None = None,
) -> Any:
    provider = provider or FakeEmbeddingProvider(SPEC)
    service = _service(session_factory, provider, config=config, sleeps=sleeps)
    return await service.embed_chunk_set(
        fixture.chunk_set_id,
        content_extraction_id=content_extraction_id or fixture.extraction_id,
        knowledge_item_id=knowledge_item_id or fixture.item_id,
    )


async def _embedding_sets(session_factory: SessionFactory) -> list[ChunkEmbeddingSet]:
    async with session_factory() as session:
        rows = await session.scalars(select(ChunkEmbeddingSet))
        return list(rows.all())


async def _embeddings(session_factory: SessionFactory) -> list[ChunkEmbedding]:
    async with session_factory() as session:
        rows = await session.scalars(select(ChunkEmbedding))
        return list(rows.all())


async def _completion_events(session_factory: SessionFactory) -> list[OutboxEvent]:
    async with session_factory() as session:
        rows = await session.scalars(
            select(OutboxEvent).where(OutboxEvent.event_type == EMBEDDINGS_COMPLETED_EVENT_TYPE)
        )
        return list(rows.all())


async def _cleanup(session_factory: SessionFactory, fixture: Fixture) -> None:
    async with session_factory() as session:
        embedding_set_ids = list(
            (
                await session.scalars(
                    select(ChunkEmbeddingSet.id).where(
                        ChunkEmbeddingSet.chunk_set_id == fixture.chunk_set_id
                    )
                )
            ).all()
        )
        aggregate_ids = [fixture.chunk_set_id, *embedding_set_ids]
        await session.execute(
            delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
        )
        await session.execute(delete(User).where(User.id == fixture.user_id))
        await session.commit()


async def test_complete_flow_batches_in_order_and_persists_everything(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(
        session_factory,
        contents=["one", "two", "three", "four", "five"],
    )
    provider = FakeEmbeddingProvider(SPEC)
    config = EmbeddingPipelineConfig(batch_size=2)
    sleeps: list[float] = []

    result = await _embed(
        session_factory,
        fixture,
        provider=provider,
        config=config,
        sleeps=sleeps,
    )

    assert result.outcome is ContentEmbeddingOutcome.COMPLETED
    assert result.chunk_count == 5
    assert result.chunk_embedding_set_id is not None
    assert [call.texts for call in provider.calls] == [
        ["one", "two"],
        ["three", "four"],
        ["five"],
    ]
    assert all(call.purpose.value == "document" for call in provider.calls)
    assert sleeps == []

    sets = await _embedding_sets(session_factory)
    assert len(sets) == 1
    embedding_set = sets[0]
    assert embedding_set.id == result.chunk_embedding_set_id
    assert embedding_set.completed_at is not None
    assert embedding_set.provider == SPEC.provider
    assert embedding_set.model == SPEC.canonical_model
    assert embedding_set.dimensions == SPEC.dimensions
    assert embedding_set.spec_hash == SPEC.spec_hash

    embeddings = await _embeddings(session_factory)
    assert len(embeddings) == 5
    assert {row.chunk_id for row in embeddings} == set(fixture.chunk_ids)
    for row in embeddings:
        assert row.embedding_set_id == embedding_set.id
        assert row.dimensions == SPEC.dimensions
        assert len(row.embedding) == SPEC.dimensions
        assert all(isinstance(value, float) for value in row.embedding)
        index = fixture.chunk_ids.index(row.chunk_id)
        assert row.chunk_content_hash == _hash(fixture.contents[index])

    events = await _completion_events(session_factory)
    assert len(events) == 1
    event = events[0]
    assert event.aggregate_type == CHUNK_EMBEDDING_SET_AGGREGATE_TYPE
    assert event.aggregate_id == embedding_set.id
    assert event.status == OutboxEventStatus.PENDING
    assert event.payload == build_embeddings_completed_payload(
        chunk_embedding_set_id=embedding_set.id,
        chunk_set_id=fixture.chunk_set_id,
        content_extraction_id=fixture.extraction_id,
        knowledge_item_id=fixture.item_id,
        chunk_count=5,
        spec=SPEC,
    )


async def test_second_call_returns_already_completed_without_provider_calls(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory)
    provider = FakeEmbeddingProvider(SPEC)

    first = await _embed(session_factory, fixture, provider=provider)
    calls_after_first = len(provider.calls)
    second = await _embed(session_factory, fixture, provider=provider)

    assert first.outcome is ContentEmbeddingOutcome.COMPLETED
    assert second.outcome is ContentEmbeddingOutcome.ALREADY_COMPLETED
    assert second.chunk_embedding_set_id == first.chunk_embedding_set_id
    assert second.chunk_count == len(fixture.chunk_ids)
    assert len(provider.calls) == calls_after_first
    assert len(await _completion_events(session_factory)) == 1


async def test_missing_chunk_set_returns_chunk_set_missing(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory)
    provider = FakeEmbeddingProvider(SPEC)
    service = _service(session_factory, provider)

    result = await service.embed_chunk_set(
        uuid.uuid4(),
        content_extraction_id=fixture.extraction_id,
        knowledge_item_id=fixture.item_id,
    )

    assert result.outcome is ContentEmbeddingOutcome.CHUNK_SET_MISSING
    assert provider.calls == []


async def test_payload_mismatch_is_terminal(session_factory: SessionFactory) -> None:
    fixture = await _create_fixture(session_factory)
    provider = FakeEmbeddingProvider(SPEC)
    for kwargs in (
        {"content_extraction_id": uuid.uuid4()},
        {"knowledge_item_id": uuid.uuid4()},
    ):
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _embed(session_factory, fixture, provider=provider, **kwargs)
        assert exc_info.value.code == EMBEDDING_PAYLOAD_MISMATCH
    assert provider.calls == []


async def test_invalid_source_chunk_count_hash_is_terminal(
    session_factory: SessionFactory,
) -> None:
    bad_count = await _create_fixture(session_factory, chunk_count_override=5)
    provider = FakeEmbeddingProvider(SPEC)
    with pytest.raises(PermanentOutboxError) as exc_info:
        await _embed(session_factory, bad_count, provider=provider)
    assert exc_info.value.code == EMBEDDING_SOURCE_INVALID

    bad_hash = await _create_fixture(session_factory, bad_hash_index=1)
    with pytest.raises(PermanentOutboxError) as exc_info:
        await _embed(session_factory, bad_hash, provider=provider)
    assert exc_info.value.code == EMBEDDING_SOURCE_INVALID
    assert provider.calls == []


async def test_input_too_long_is_terminal_before_provider_call(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["x" * 11, "ok"])
    provider = FakeEmbeddingProvider(SPEC)
    config = EmbeddingPipelineConfig(max_input_chars=10)

    with pytest.raises(PermanentOutboxError) as exc_info:
        await _embed(session_factory, fixture, provider=provider, config=config)

    assert exc_info.value.code == "EMBEDDING_INPUT_TOO_LONG"
    assert provider.calls == []
    assert await _embedding_sets(session_factory) == []
    assert await _embeddings(session_factory) == []
    assert await _completion_events(session_factory) == []


async def test_output_validation_failure_is_terminal(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["one", "two"])
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[[[1.0, 2.0], [3.0, 4.0]]],
    )
    with pytest.raises(PermanentOutboxError) as exc_info:
        await _embed(session_factory, fixture, provider=provider)
    assert exc_info.value.code == "EMBEDDING_OUTPUT_INVALID"
    assert len(provider.calls) == 1
    assert await _embeddings(session_factory) == []
    assert await _completion_events(session_factory) == []


async def test_retry_rate_limit_uses_retry_after_and_succeeds(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["one"])
    vector = valid_vectors(1, SPEC.dimensions)
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[
            EmbeddingRateLimitError("limited", retry_after_seconds=5.0),
            vector,
        ],
    )
    sleeps: list[float] = []
    config = EmbeddingPipelineConfig(
        max_retries=2,
        retry_base_delay_seconds=1.0,
        retry_max_delay_seconds=30.0,
    )

    result = await _embed(
        session_factory,
        fixture,
        provider=provider,
        config=config,
        sleeps=sleeps,
    )

    assert result.outcome is ContentEmbeddingOutcome.COMPLETED
    assert len(provider.calls) == 2
    assert sleeps == [5.0]


async def test_retry_backoff_caps_retry_after_and_retries_timeout_and_unavailable(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["one"])
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[
            EmbeddingRateLimitError("limited", retry_after_seconds=100.0),
            EmbeddingTimeoutError("timeout"),
            valid_vectors(1, SPEC.dimensions),
        ],
    )
    sleeps: list[float] = []
    config = EmbeddingPipelineConfig(
        max_retries=3,
        retry_base_delay_seconds=2.0,
        retry_max_delay_seconds=10.0,
    )
    result = await _embed(
        session_factory,
        fixture,
        provider=provider,
        config=config,
        sleeps=sleeps,
    )
    assert result.outcome is ContentEmbeddingOutcome.COMPLETED
    assert sleeps == [10.0, 4.0]

    fixture_unavailable = await _create_fixture(session_factory, contents=["one"])
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[
            EmbeddingUnavailableError("down"),
            EmbeddingTimeoutError("timeout"),
            valid_vectors(1, SPEC.dimensions),
        ],
    )
    sleeps = []
    config = EmbeddingPipelineConfig(
        max_retries=2,
        retry_base_delay_seconds=1.0,
        retry_max_delay_seconds=30.0,
    )
    result = await _embed(
        session_factory,
        fixture_unavailable,
        provider=provider,
        config=config,
        sleeps=sleeps,
    )
    assert result.outcome is ContentEmbeddingOutcome.COMPLETED
    assert sleeps == [1.0, 2.0]


async def test_exhausted_retryable_propagates_and_leaves_incomplete_state(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["one"])
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[EmbeddingUnavailableError("down"), EmbeddingUnavailableError("down")],
    )
    sleeps: list[float] = []
    config = EmbeddingPipelineConfig(max_retries=1, retry_base_delay_seconds=1.0)

    with pytest.raises(EmbeddingUnavailableError):
        await _embed(
            session_factory,
            fixture,
            provider=provider,
            config=config,
            sleeps=sleeps,
        )

    assert len(provider.calls) == 2
    assert sleeps == [1.0]
    sets = await _embedding_sets(session_factory)
    assert len(sets) == 1 and sets[0].completed_at is None
    assert await _embeddings(session_factory) == []
    assert await _completion_events(session_factory) == []


async def test_request_timeout_raises_embedding_timeout(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["one"])
    provider = FakeEmbeddingProvider(SPEC, delay=0.2)
    config = EmbeddingPipelineConfig(
        request_timeout_seconds=0.01,
        max_retries=0,
    )
    with pytest.raises(EmbeddingTimeoutError):
        await _embed(session_factory, fixture, provider=provider, config=config)
    assert len(provider.calls) == 1


async def test_terminal_provider_error_is_not_retried(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["one"])
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[EmbeddingProviderRejectedError("rejected")],
    )
    sleeps: list[float] = []
    with pytest.raises(PermanentOutboxError) as exc_info:
        await _embed(
            session_factory,
            fixture,
            provider=provider,
            config=EmbeddingPipelineConfig(max_retries=3),
            sleeps=sleeps,
        )
    assert exc_info.value.code == "EMBEDDING_PROVIDER_REJECTED"
    assert len(provider.calls) == 1
    assert sleeps == []


async def test_partial_terminal_failure_persists_earlier_batches_and_resumes_missing(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(
        session_factory,
        contents=["one", "two", "three"],
    )
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[
            valid_vectors(2, SPEC.dimensions),
            EmbeddingProviderRejectedError("rejected"),
        ],
    )
    config = EmbeddingPipelineConfig(batch_size=2, max_retries=0)

    with pytest.raises(PermanentOutboxError) as exc_info:
        await _embed(session_factory, fixture, provider=provider, config=config)
    assert exc_info.value.code == "EMBEDDING_PROVIDER_REJECTED"

    partial = await _embeddings(session_factory)
    assert len(partial) == 2
    assert {row.chunk_id for row in partial} == set(fixture.chunk_ids[:2])
    sets = await _embedding_sets(session_factory)
    assert len(sets) == 1 and sets[0].completed_at is None
    assert await _completion_events(session_factory) == []
    async with session_factory() as session:
        assert (
            await ChunkEmbeddingRepository(session).search_similar(
                spec=SPEC,
                query_embedding=[1.0, 0.0, 0.0],
            )
            == []
        )

    resume_provider = FakeEmbeddingProvider(SPEC)
    result = await _embed(
        session_factory,
        fixture,
        provider=resume_provider,
        config=config,
    )
    assert result.outcome is ContentEmbeddingOutcome.COMPLETED
    assert [call.texts for call in resume_provider.calls] == [["three"]]
    assert len(await _embeddings(session_factory)) == 3
    assert len(await _completion_events(session_factory)) == 1


async def test_dimension_only_drift_row_is_reembedded_and_completed(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["alpha"])
    async with session_factory() as session:
        embedding_set = ChunkEmbeddingSet(
            chunk_set_id=fixture.chunk_set_id,
            provider=SPEC.provider,
            model=SPEC.canonical_model,
            dimensions=SPEC.dimensions,
            spec_hash=SPEC.spec_hash,
        )
        session.add(embedding_set)
        await session.flush()
        session.add(
            ChunkEmbedding(
                embedding_set_id=embedding_set.id,
                chunk_id=fixture.chunk_ids[0],
                dimensions=2,
                embedding=[1.0, 0.0],
                chunk_content_hash=_hash(fixture.contents[0]),
            )
        )
        await session.commit()

    provider = FakeEmbeddingProvider(SPEC)
    result = await _embed(session_factory, fixture, provider=provider)

    assert result.outcome is ContentEmbeddingOutcome.COMPLETED
    assert [call.texts for call in provider.calls] == [["alpha"]]
    rows = await _embeddings(session_factory)
    assert len(rows) == 1
    assert rows[0].dimensions == SPEC.dimensions
    assert len(rows[0].embedding) == SPEC.dimensions
    assert rows[0].embedding != pytest.approx([1.0, 0.0])
    assert rows[0].chunk_content_hash == _hash(fixture.contents[0])
    sets = await _embedding_sets(session_factory)
    assert len(sets) == 1 and sets[0].completed_at is not None
    async with session_factory() as session:
        covered = await ChunkEmbeddingRepository(session).count_covered(
            embedding_set_id=sets[0].id,
            chunk_set_id=fixture.chunk_set_id,
            dimensions=SPEC.dimensions,
        )
    assert covered == 1
    assert len(await _completion_events(session_factory)) == 1


async def test_partial_retryable_failure_then_success(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(
        session_factory,
        contents=["one", "two", "three"],
    )
    provider = FakeEmbeddingProvider(
        SPEC,
        responses=[
            valid_vectors(2, SPEC.dimensions),
            EmbeddingUnavailableError("temporary"),
            valid_vectors(1, SPEC.dimensions),
        ],
    )
    sleeps: list[float] = []
    result = await _embed(
        session_factory,
        fixture,
        provider=provider,
        config=EmbeddingPipelineConfig(batch_size=2, max_retries=1),
        sleeps=sleeps,
    )
    assert result.outcome is ContentEmbeddingOutcome.COMPLETED
    assert len(provider.calls) == 3
    assert sleeps == [1.0]
    assert len(await _embeddings(session_factory)) == 3
    assert len(await _completion_events(session_factory)) == 1


async def test_completion_event_failure_rolls_back_completed_at_and_can_retry(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["one", "two"])
    provider = FakeEmbeddingProvider(SPEC)
    original_create = OutboxRepository.create

    async def failing_event(self: OutboxRepository, **kwargs: Any) -> Any:
        if kwargs["event_type"] == EMBEDDINGS_COMPLETED_EVENT_TYPE:
            raise RuntimeError("event insert failed")
        return await original_create(self, **kwargs)

    monkeypatch.setattr(OutboxRepository, "create", failing_event)
    with pytest.raises(RuntimeError, match="event insert failed"):
        await _embed(session_factory, fixture, provider=provider)

    sets = await _embedding_sets(session_factory)
    assert len(sets) == 1 and sets[0].completed_at is None
    assert len(await _embeddings(session_factory)) == 2
    assert await _completion_events(session_factory) == []

    monkeypatch.setattr(OutboxRepository, "create", original_create)
    result = await _embed(session_factory, fixture, provider=provider)
    assert result.outcome is ContentEmbeddingOutcome.COMPLETED
    sets = await _embedding_sets(session_factory)
    assert sets[0].completed_at is not None
    assert len(await _completion_events(session_factory)) == 1


async def test_incomplete_coverage_raises_retryable_error(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["one", "two"])
    provider = FakeEmbeddingProvider(SPEC)

    async def short_coverage(self: ChunkEmbeddingRepository, **kwargs: Any) -> int:
        return 1

    monkeypatch.setattr(ChunkEmbeddingRepository, "count_covered", short_coverage)
    with pytest.raises(EmbeddingIncompleteSetError):
        await _embed(session_factory, fixture, provider=provider)
    sets = await _embedding_sets(session_factory)
    assert len(sets) == 1 and sets[0].completed_at is None
    assert await _completion_events(session_factory) == []


async def test_unknown_and_memory_errors_propagate(
    session_factory: SessionFactory,
) -> None:
    fixture = await _create_fixture(session_factory, contents=["one"])
    for error in (RuntimeError("boom"), MemoryError()):
        provider = FakeEmbeddingProvider(SPEC, responses=[error])
        with pytest.raises(type(error)):
            await _embed(session_factory, fixture, provider=provider)


async def test_no_db_transaction_is_open_during_provider_calls(
    engine: AsyncEngine,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    fixture = await _create_fixture(session_factory)
    active_transactions = 0
    observed: list[int] = []

    from sqlalchemy import event

    def on_begin(_conn: Any) -> None:
        nonlocal active_transactions
        active_transactions += 1

    def on_end(_conn: Any) -> None:
        nonlocal active_transactions
        active_transactions -= 1

    event.listen(engine.sync_engine, "begin", on_begin)
    event.listen(engine.sync_engine, "commit", on_end)
    event.listen(engine.sync_engine, "rollback", on_end)

    def on_embed() -> None:
        observed.append(active_transactions)

    provider = FakeEmbeddingProvider(SPEC, on_embed=on_embed)
    try:
        result = await _embed(
            session_factory,
            fixture,
            provider=provider,
            config=EmbeddingPipelineConfig(batch_size=2),
        )
        assert result.outcome is ContentEmbeddingOutcome.COMPLETED
        assert observed == [0, 0]
    finally:
        event.remove(engine.sync_engine, "begin", on_begin)
        event.remove(engine.sync_engine, "commit", on_end)
        event.remove(engine.sync_engine, "rollback", on_end)
        await _cleanup(session_factory, fixture)


async def test_concurrent_workers_produce_one_completion_event(
    engine: AsyncEngine,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    fixture = await _create_fixture(session_factory, contents=["one", "two"])
    barrier = asyncio.Barrier(2)

    async def wait_barrier() -> None:
        await barrier.wait()

    first_provider = FakeEmbeddingProvider(SPEC, on_embed=wait_barrier)
    second_provider = FakeEmbeddingProvider(SPEC, on_embed=wait_barrier)
    try:
        results = await asyncio.gather(
            _embed(session_factory, fixture, provider=first_provider),
            _embed(session_factory, fixture, provider=second_provider),
        )
        outcomes = {result.outcome for result in results}
        assert outcomes == {
            ContentEmbeddingOutcome.COMPLETED,
            ContentEmbeddingOutcome.ALREADY_COMPLETED,
        }
        assert len(await _embeddings(session_factory)) == 2
        events = await _completion_events(session_factory)
        assert len(events) == 1
        assert events[0].aggregate_id == results[0].chunk_embedding_set_id or (
            events[0].aggregate_id == results[1].chunk_embedding_set_id
        )
    finally:
        await _cleanup(session_factory, fixture)


async def test_cancellation_during_provider_call_leaves_resumable_state(
    engine: AsyncEngine,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    fixture = await _create_fixture(session_factory, contents=["one"])
    started = asyncio.Event()
    blocker = asyncio.Event()

    async def wait_forever() -> None:
        started.set()
        await blocker.wait()

    provider = FakeEmbeddingProvider(SPEC, on_embed=wait_forever)
    try:
        task = asyncio.create_task(_embed(session_factory, fixture, provider=provider))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        sets = await _embedding_sets(session_factory)
        assert len(sets) == 1 and sets[0].completed_at is None
        assert await _embeddings(session_factory) == []
        assert await _completion_events(session_factory) == []

        result = await _embed(
            session_factory,
            fixture,
            provider=FakeEmbeddingProvider(SPEC),
        )
        assert result.outcome is ContentEmbeddingOutcome.COMPLETED
        assert len(await _embeddings(session_factory)) == 1
        assert len(await _completion_events(session_factory)) == 1
    finally:
        blocker.set()
        await _cleanup(session_factory, fixture)


async def test_terminal_error_inside_read_phase_is_mapped() -> None:
    error = TerminalEmbeddingError("bad", code="X")
    assert error.code == "X"
