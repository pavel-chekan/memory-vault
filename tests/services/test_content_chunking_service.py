import asyncio
import hashlib
import threading
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content import normalize
from memory_vault.content.chunking import (
    CHUNKING_SPECS,
    CURRENT_CHUNKING_SPEC,
    Chunk,
    ChunkingConfig,
    ChunkingSpec,
    RetryableChunkingError,
)
from memory_vault.content.embeddings import DEFAULT_EMBEDDING_SPEC
from memory_vault.content.extraction import (
    ExtractionStatus,
    ExtractorType,
    TerminalExtractionError,
    TextExtractor,
)
from memory_vault.models.content_chunk import ContentChunk
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.user import User
from memory_vault.repositories.content_chunks import (
    ContentChunkRepository,
    ContentChunkSetRepository,
)
from memory_vault.repositories.content_extractions import ContentExtractionRepository
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.services import content_chunking as chunking_module
from memory_vault.services.content_chunking import (
    CHUNKING_EMPTY_CONTENT,
    CHUNKING_MEMORY,
    CHUNKING_PAYLOAD_MISMATCH,
    CHUNKING_REQUESTED_EVENT_TYPE,
    CHUNKING_SOURCE_CHANGED,
    CHUNKING_SOURCE_INVALID,
    CHUNKING_SOURCE_METADATA_INVALID,
    CHUNKING_SOURCE_NOT_SUCCESS,
    CHUNKING_SPEC_UNSUPPORTED,
    CONTENT_CHUNK_SET_AGGREGATE_TYPE,
    CONTENT_CHUNKED_EVENT_TYPE,
    CONTENT_EXTRACTION_AGGREGATE_TYPE,
    ContentChunkingOutcome,
    ContentChunkingResult,
    ContentChunkingService,
    build_chunking_requested_payload,
)
from memory_vault.services.content_embedding import (
    EMBEDDING_REQUESTED_EVENT_TYPE,
    build_embedding_requested_payload,
)
from memory_vault.services.content_extraction import (
    ContentExtractionOutcome,
    ContentExtractionService,
)
from memory_vault.services.outbox import PermanentOutboxError

SessionFactory = async_sessionmaker[AsyncSession]


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def _create_extraction(
    session_factory: SessionFactory,
    *,
    extractor_type: ExtractorType = ExtractorType.TEXT,
    content: str | None = "alpha beta\n\ngamma delta",
    title: str | None = "Extraction title",
    metadata: dict[str, Any] | None = None,
    status: ExtractionStatus = ExtractionStatus.SUCCESS,
    content_hash: str | None = None,
    source_type: KnowledgeSourceType | None = None,
) -> tuple[ContentExtraction, KnowledgeItem, uuid.UUID]:
    if source_type is None:
        source_type = (
            KnowledgeSourceType.PDF
            if extractor_type is ExtractorType.PDF
            else KnowledgeSourceType.TELEGRAM_MESSAGE
        )
    if metadata is None:
        metadata = {}
    if status is ExtractionStatus.SUCCESS:
        assert content is not None
        if content_hash is None:
            content_hash = _hash(content)
        extraction_kwargs: dict[str, Any] = {
            "extractor_type": extractor_type,
            "extractor_version": 1,
            "status": status,
            "title": title,
            "content": content,
            "content_hash": content_hash,
            "extraction_metadata": metadata,
        }
    elif status is ExtractionStatus.EMPTY:
        extraction_kwargs = {
            "extractor_type": extractor_type,
            "extractor_version": 1,
            "status": status,
            "title": None,
            "content": None,
            "content_hash": None,
            "extraction_metadata": metadata,
            "empty_reason": "EMPTY_TEXT",
        }
    else:
        extraction_kwargs = {
            "extractor_type": extractor_type,
            "extractor_version": 1,
            "status": status,
            "title": None,
            "content": None,
            "content_hash": None,
            "extraction_metadata": metadata,
            "error_code": "EXTRACTION_FAILED",
            "error_message": "boom",
        }

    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Chunking")
        session.add(user)
        await session.flush()
        item = KnowledgeItem(
            user_id=user.id,
            source_type=source_type,
            source_id=uuid.uuid4(),
            title="item title",
            content="source item content",
            content_hash=_hash("source item content"),
            status=KnowledgeItemStatus.PENDING,
        )
        session.add(item)
        await session.flush()
        extraction = ContentExtraction(knowledge_item_id=item.id, **extraction_kwargs)
        session.add(extraction)
        await session.commit()
        await session.refresh(user)
        await session.refresh(item)
        await session.refresh(extraction)
    return extraction, item, user.id


async def _cleanup(session_factory: Any, *, user_id: uuid.UUID) -> None:
    async with session_factory() as session:
        item_ids = list(
            (
                await session.scalars(
                    select(KnowledgeItem.id).where(KnowledgeItem.user_id == user_id)
                )
            ).all()
        )
        aggregate_ids: list[uuid.UUID] = list(item_ids)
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
        if aggregate_ids:
            await session.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
            )
        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()


def _spec(target: int = 3, max_tokens: int = 4, overlap: int = 0) -> ChunkingSpec:
    return ChunkingSpec(
        config=ChunkingConfig(
            target_tokens=target,
            max_tokens=max_tokens,
            overlap_tokens=overlap,
        )
    )


async def _chunk(
    session_factory: SessionFactory,
    extraction_id: uuid.UUID,
    knowledge_item_id: uuid.UUID,
    *,
    spec: ChunkingSpec = CURRENT_CHUNKING_SPEC,
) -> ContentChunkingResult:
    async with session_factory() as session:
        return await ContentChunkingService(session, spec=spec).chunk_extraction(
            extraction_id,
            knowledge_item_id=knowledge_item_id,
        )


async def _sets_for(
    session_factory: SessionFactory, extraction_id: uuid.UUID
) -> list[ContentChunkSet]:
    async with session_factory() as session:
        return await ContentChunkSetRepository(session).list_by_extraction(extraction_id)


async def _chunks_for(session_factory: SessionFactory, set_id: uuid.UUID) -> list[ContentChunk]:
    async with session_factory() as session:
        return await ContentChunkRepository(session).list_for_set(set_id)


async def _events_for(
    session_factory: SessionFactory,
    *,
    event_type: str,
    aggregate_id: uuid.UUID | None = None,
) -> list[OutboxEvent]:
    async with session_factory() as session:
        stmt = select(OutboxEvent).where(OutboxEvent.event_type == event_type)
        if aggregate_id is not None:
            stmt = stmt.where(OutboxEvent.aggregate_id == aggregate_id)
        result = await session.scalars(stmt)
        return list(result.all())


async def test_text_extraction_builds_set_chunks_and_completion_event(
    session_factory: SessionFactory,
) -> None:
    content = "# Heading\n\nalpha beta\n\ngamma delta"
    metadata = {"links": ["https://example.com"]}
    extraction, item, user_id = await _create_extraction(
        session_factory,
        extractor_type=ExtractorType.TEXT,
        content=content,
        title="  My title  ",
        metadata=metadata,
    )
    spec = _spec(target=3, max_tokens=4, overlap=0)

    try:
        async with session_factory() as session:
            item_before = await session.get(KnowledgeItem, item.id)
            extraction_before = await session.get(ContentExtraction, extraction.id)
            assert item_before is not None and extraction_before is not None
            item_snapshot = (
                item_before.content,
                item_before.content_hash,
                item_before.status,
                item_before.title,
            )
            extraction_snapshot = (
                extraction_before.status,
                extraction_before.content,
                extraction_before.content_hash,
                extraction_before.title,
                extraction_before.extraction_metadata,
            )

        result = await _chunk(session_factory, extraction.id, item.id, spec=spec)

        assert result.outcome is ContentChunkingOutcome.CREATED
        assert result.chunk_set_id is not None
        assert result.chunk_count is not None
        assert result.total_tokens is not None

        sets = await _sets_for(session_factory, extraction.id)
        assert len(sets) == 1
        chunk_set = sets[0]
        assert chunk_set.id == result.chunk_set_id
        assert chunk_set.content_extraction_id == extraction.id
        assert chunk_set.knowledge_item_id == item.id
        assert chunk_set.strategy_name == spec.strategy_name
        assert chunk_set.strategy_version == spec.strategy_version
        assert chunk_set.tokenizer_name == spec.tokenizer_name
        assert chunk_set.tokenizer_version == spec.tokenizer_version
        assert chunk_set.target_tokens == 3
        assert chunk_set.max_tokens == 4
        assert chunk_set.overlap_tokens == 0
        assert chunk_set.config_hash == spec.config_hash
        assert (
            chunk_set.chunk_count
            == result.chunk_count
            == len(await _chunks_for(session_factory, chunk_set.id))
        )
        assert chunk_set.total_tokens == result.total_tokens
        assert chunk_set.source_content_hash == extraction.content_hash
        assert chunk_set.source_title == "  My title  "
        assert chunk_set.source_metadata == metadata

        chunks = await _chunks_for(session_factory, chunk_set.id)
        assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
        assert sum(chunk.token_count for chunk in chunks) == chunk_set.total_tokens
        for chunk in chunks:
            assert chunk.content == content[chunk.start_char : chunk.end_char]
            assert chunk.content_hash == _hash(chunk.content)
            assert chunk.page_start is None
            assert chunk.page_end is None
            assert chunk.chunk_metadata == {}
        assert chunks[0].heading_path == [{"level": 1, "text": "Heading"}]

        events = await _events_for(
            session_factory,
            event_type=CONTENT_CHUNKED_EVENT_TYPE,
            aggregate_id=chunk_set.id,
        )
        assert len(events) == 1
        event = events[0]
        assert event.aggregate_type == CONTENT_CHUNK_SET_AGGREGATE_TYPE
        assert event.aggregate_id == chunk_set.id
        assert event.status == OutboxEventStatus.PENDING
        assert event.payload == {
            "chunk_set_id": str(chunk_set.id),
            "content_extraction_id": str(extraction.id),
            "knowledge_item_id": str(item.id),
            "chunk_count": chunk_set.chunk_count,
            "total_tokens": chunk_set.total_tokens,
            "strategy_name": spec.strategy_name,
            "strategy_version": spec.strategy_version,
            "tokenizer_name": spec.tokenizer_name,
            "tokenizer_version": spec.tokenizer_version,
            "config_hash": spec.config_hash,
        }

        embedding_events = await _events_for(
            session_factory,
            event_type=EMBEDDING_REQUESTED_EVENT_TYPE,
            aggregate_id=chunk_set.id,
        )
        assert len(embedding_events) == 1
        embedding_event = embedding_events[0]
        assert embedding_event.aggregate_type == CONTENT_CHUNK_SET_AGGREGATE_TYPE
        assert embedding_event.status == OutboxEventStatus.PENDING
        assert embedding_event.payload == build_embedding_requested_payload(
            chunk_set_id=chunk_set.id,
            content_extraction_id=extraction.id,
            knowledge_item_id=item.id,
            chunk_count=chunk_set.chunk_count,
            spec=DEFAULT_EMBEDDING_SPEC,
        )

        async with session_factory() as session:
            item_after = await session.get(KnowledgeItem, item.id)
            extraction_after = await session.get(ContentExtraction, extraction.id)
        assert item_after is not None
        assert (
            item_after.content,
            item_after.content_hash,
            item_after.status,
            item_after.title,
        ) == item_snapshot
        assert extraction_after is not None
        assert (
            extraction_after.status,
            extraction_after.content,
            extraction_after.content_hash,
            extraction_after.title,
            extraction_after.extraction_metadata,
        ) == extraction_snapshot
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_pdf_extraction_maps_pages_and_offsets(session_factory: SessionFactory) -> None:
    content = "alpha beta\n\ngamma delta"
    metadata = {
        "pages": [
            {"page_number": 1, "start": 0, "end": 10},
            {"page_number": 3, "start": 12, "end": 23},
        ],
        "author": "Tester",
    }
    extraction, item, user_id = await _create_extraction(
        session_factory,
        extractor_type=ExtractorType.PDF,
        content=content,
        metadata=metadata,
    )
    spec = _spec(target=3, max_tokens=4, overlap=0)

    try:
        result = await _chunk(session_factory, extraction.id, item.id, spec=spec)

        assert result.outcome is ContentChunkingOutcome.CREATED
        assert result.chunk_set_id is not None
        chunks = await _chunks_for(session_factory, result.chunk_set_id)
        assert len(chunks) == 2
        first, second = chunks
        assert first.content == "alpha beta"
        assert first.start_char == 0
        assert first.end_char == 10
        assert first.page_start == 1
        assert first.page_end == 1
        assert first.chunk_metadata == {"page_numbers": [1]}
        assert second.content == "gamma delta"
        assert second.start_char == 12
        assert second.end_char == 23
        assert second.page_start == 3
        assert second.page_end == 3
        assert second.chunk_metadata == {"page_numbers": [3]}
        for chunk in chunks:
            assert chunk.content == content[chunk.start_char : chunk.end_char]
            assert chunk.content_hash == _hash(chunk.content)

        sets = await _sets_for(session_factory, extraction.id)
        assert len(sets) == 1
        assert sets[0].source_metadata == metadata
        assert sets[0].source_content_hash == extraction.content_hash
        assert sets[0].source_title == extraction.title
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_idempotent_repeat_returns_already_exists(
    session_factory: SessionFactory,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)
    spec = _spec()

    try:
        first = await _chunk(session_factory, extraction.id, item.id, spec=spec)
        second = await _chunk(session_factory, extraction.id, item.id, spec=spec)

        assert first.outcome is ContentChunkingOutcome.CREATED
        assert second.outcome is ContentChunkingOutcome.ALREADY_EXISTS
        assert second.chunk_set_id == first.chunk_set_id
        assert second.chunk_count == first.chunk_count
        assert second.total_tokens == first.total_tokens
        assert len(await _sets_for(session_factory, extraction.id)) == 1
        assert (
            len(
                await _events_for(
                    session_factory,
                    event_type=CONTENT_CHUNKED_EVENT_TYPE,
                    aggregate_id=first.chunk_set_id,
                )
            )
            == 1
        )
        embedding_events = await _events_for(
            session_factory,
            event_type=EMBEDDING_REQUESTED_EVENT_TYPE,
            aggregate_id=first.chunk_set_id,
        )
        assert len(embedding_events) == 1
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_missing_extraction_returns_extraction_missing(
    session_factory: SessionFactory,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)
    try:
        result = await _chunk(session_factory, uuid.uuid4(), item.id)
        assert result.outcome is ContentChunkingOutcome.EXTRACTION_MISSING
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_knowledge_item_mismatch_is_terminal_payload_error(
    session_factory: SessionFactory,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)
    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _chunk(session_factory, extraction.id, uuid.uuid4())
        assert exc_info.value.code == CHUNKING_PAYLOAD_MISMATCH
        assert await _sets_for(session_factory, extraction.id) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


@pytest.mark.parametrize("status", [ExtractionStatus.EMPTY, ExtractionStatus.FAILED])
async def test_non_success_extraction_is_terminal(
    session_factory: SessionFactory,
    status: ExtractionStatus,
) -> None:
    extraction, item, user_id = await _create_extraction(
        session_factory,
        status=status,
    )
    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id)
        assert exc_info.value.code == CHUNKING_SOURCE_NOT_SUCCESS
        assert await _sets_for(session_factory, extraction.id) == []
        assert await _events_for(session_factory, event_type=CONTENT_CHUNKED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_success_without_content_is_terminal_source_invalid(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)
    fake = SimpleNamespace(
        id=extraction.id,
        knowledge_item_id=item.id,
        extractor_type=ExtractorType.TEXT,
        status=ExtractionStatus.SUCCESS,
        content=None,
        content_hash="a" * 64,
        title=None,
        extraction_metadata={},
    )

    async def fake_get_by_id(self: ContentExtractionRepository, extraction_id: uuid.UUID) -> Any:
        return fake if extraction_id == extraction.id else None

    monkeypatch.setattr(ContentExtractionRepository, "get_by_id", fake_get_by_id)
    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id)
        assert exc_info.value.code == CHUNKING_SOURCE_INVALID
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_empty_content_is_terminal_error(session_factory: SessionFactory) -> None:
    extraction, item, user_id = await _create_extraction(session_factory, content="")
    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id)
        assert exc_info.value.code == CHUNKING_EMPTY_CONTENT
        assert await _sets_for(session_factory, extraction.id) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_unsupported_spec_is_terminal(session_factory: SessionFactory) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)
    bad_spec = ChunkingSpec(strategy_name="unknown")
    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id, spec=bad_spec)
        assert exc_info.value.code == CHUNKING_SPEC_UNSUPPORTED
        assert await _sets_for(session_factory, extraction.id) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_pdf_invalid_metadata_is_terminal(session_factory: SessionFactory) -> None:
    extraction, item, user_id = await _create_extraction(
        session_factory,
        extractor_type=ExtractorType.PDF,
        metadata={"pages": [{"page_number": 1, "start": 0, "end": 999}]},
    )
    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert exc_info.value.code == CHUNKING_SOURCE_METADATA_INVALID
        assert await _sets_for(session_factory, extraction.id) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_pdf_chunk_missing_page_mapping_is_terminal(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = "alpha beta"
    extraction, item, user_id = await _create_extraction(
        session_factory,
        extractor_type=ExtractorType.PDF,
        content=content,
        metadata={"pages": [{"page_number": 1, "start": 0, "end": len(content)}]},
    )

    class _BadStrategy:
        def chunk(self, text: str, *, page_spans: tuple[Any, ...] = ()) -> tuple[Chunk, ...]:
            return (
                Chunk(
                    content=text,
                    start_char=0,
                    end_char=len(text),
                    token_count=2,
                    page_start=None,
                    page_end=None,
                ),
            )

    monkeypatch.setattr(
        chunking_module,
        "build_strategy",
        lambda spec: _BadStrategy(),
    )
    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert exc_info.value.code == CHUNKING_SOURCE_METADATA_INVALID
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_source_changed_between_read_and_write_is_retryable(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)
    original = ContentExtractionRepository.get_for_update

    async def changed(
        self: ContentExtractionRepository,
        extraction_id: uuid.UUID,
    ) -> ContentExtraction | None:
        row = await original(self, extraction_id)
        if row is not None:
            row.content_hash = "0" * 64
        return row

    monkeypatch.setattr(ContentExtractionRepository, "get_for_update", changed)
    try:
        with pytest.raises(RetryableChunkingError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert exc_info.value.code == CHUNKING_SOURCE_CHANGED
        assert await _sets_for(session_factory, extraction.id) == []
        assert await _events_for(session_factory, event_type=CONTENT_CHUNKED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_memory_error_is_retryable_and_writes_nothing(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)

    def boom(snapshot: Any, spec: Any) -> Any:
        raise MemoryError("oom")

    monkeypatch.setattr(
        ContentChunkingService,
        "_compute_chunks",
        staticmethod(boom),
    )
    try:
        with pytest.raises(RetryableChunkingError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert exc_info.value.code == CHUNKING_MEMORY
        assert await _sets_for(session_factory, extraction.id) == []
        assert await _events_for(session_factory, event_type=CONTENT_CHUNKED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_chunk_insert_failure_rolls_back_set_and_event(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)

    async def failing_insert(self: ContentChunkRepository, rows: Any) -> int:
        raise RuntimeError("child insert failed")

    monkeypatch.setattr(ContentChunkRepository, "insert_many", failing_insert)
    try:
        with pytest.raises(RuntimeError, match="child insert failed"):
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert await _sets_for(session_factory, extraction.id) == []
        async with session_factory() as session:
            assert await session.scalar(select(func.count()).select_from(ContentChunk)) == 0
        assert await _events_for(session_factory, event_type=CONTENT_CHUNKED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_completion_event_failure_rolls_back_set_and_chunks(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)
    original_create = OutboxRepository.create

    async def failing_event(self: OutboxRepository, **kwargs: Any) -> Any:
        if kwargs["event_type"] == CONTENT_CHUNKED_EVENT_TYPE:
            raise RuntimeError("event insert failed")
        return await original_create(self, **kwargs)

    monkeypatch.setattr(OutboxRepository, "create", failing_event)
    try:
        with pytest.raises(RuntimeError, match="event insert failed"):
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert await _sets_for(session_factory, extraction.id) == []
        async with session_factory() as session:
            assert await session.scalar(select(func.count()).select_from(ContentChunk)) == 0
        assert await _events_for(session_factory, event_type=CONTENT_CHUNKED_EVENT_TYPE) == []
        assert await _events_for(session_factory, event_type=EMBEDDING_REQUESTED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_embedding_request_event_failure_rolls_back_set_and_chunks(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)
    original_create = OutboxRepository.create

    async def failing_event(self: OutboxRepository, **kwargs: Any) -> Any:
        if kwargs["event_type"] == EMBEDDING_REQUESTED_EVENT_TYPE:
            raise RuntimeError("embedding event insert failed")
        return await original_create(self, **kwargs)

    monkeypatch.setattr(OutboxRepository, "create", failing_event)
    try:
        with pytest.raises(RuntimeError, match="embedding event insert failed"):
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert await _sets_for(session_factory, extraction.id) == []
        async with session_factory() as session:
            assert await session.scalar(select(func.count()).select_from(ContentChunk)) == 0
        assert await _events_for(session_factory, event_type=CONTENT_CHUNKED_EVENT_TYPE) == []
        assert await _events_for(session_factory, event_type=EMBEDDING_REQUESTED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


# --- trigger from ContentExtractionService -------------------------------


async def _create_message_item(
    session_factory: SessionFactory,
    *,
    content: str = "hello world",
) -> tuple[KnowledgeItem, uuid.UUID]:
    normalized = normalize(content)
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Trigger")
        session.add(user)
        await session.flush()
        item = KnowledgeItem(
            user_id=user.id,
            source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
            source_id=uuid.uuid4(),
            title="Item title",
            content=normalized.content,
            content_hash=normalized.content_hash,
            status=KnowledgeItemStatus.PENDING,
        )
        session.add(item)
        await session.commit()
        await session.refresh(item)
        await session.refresh(user)
    return item, user.id


async def test_extraction_success_emits_one_chunking_request(
    session_factory: SessionFactory,
) -> None:
    item, user_id = await _create_message_item(session_factory)
    try:
        async with session_factory() as session:
            result = await ContentExtractionService(session).extract_for_item(item.id)
        assert result.outcome is ContentExtractionOutcome.PERSISTED
        assert result.status is ExtractionStatus.SUCCESS

        async with session_factory() as session:
            extraction = await session.scalar(
                select(ContentExtraction).where(ContentExtraction.knowledge_item_id == item.id)
            )
        assert extraction is not None
        events = await _events_for(
            session_factory,
            event_type=CHUNKING_REQUESTED_EVENT_TYPE,
        )
        assert len(events) == 1
        event = events[0]
        assert event.aggregate_type == CONTENT_EXTRACTION_AGGREGATE_TYPE
        assert event.aggregate_id == extraction.id
        assert event.status == OutboxEventStatus.PENDING
        assert event.payload == build_chunking_requested_payload(
            content_extraction_id=extraction.id,
            knowledge_item_id=item.id,
        )

        async with session_factory() as session:
            again = await ContentExtractionService(session).extract_for_item(item.id)
        assert again.outcome is ContentExtractionOutcome.ALREADY_EXISTS
        events_after = await _events_for(
            session_factory,
            event_type=CHUNKING_REQUESTED_EVENT_TYPE,
        )
        assert len(events_after) == 1
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_empty_extraction_emits_no_chunking_request(
    session_factory: SessionFactory,
) -> None:
    item, user_id = await _create_message_item(session_factory, content="   ")
    try:
        async with session_factory() as session:
            result = await ContentExtractionService(session).extract_for_item(item.id)
        assert result.status is ExtractionStatus.EMPTY
        assert await _events_for(session_factory, event_type=CHUNKING_REQUESTED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_failed_extraction_emits_no_chunking_request(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item, user_id = await _create_message_item(session_factory)

    async def terminal(self: TextExtractor, source: Any) -> Any:
        raise TerminalExtractionError("TEST_TERMINAL", "boom")

    monkeypatch.setattr(TextExtractor, "extract", terminal)
    try:
        with pytest.raises(PermanentOutboxError):
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)
        assert await _events_for(session_factory, event_type=CHUNKING_REQUESTED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_extraction_trigger_failure_rolls_back_extraction(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item, user_id = await _create_message_item(session_factory)
    original_create = OutboxRepository.create

    async def failing_event(self: OutboxRepository, **kwargs: Any) -> Any:
        if kwargs["event_type"] == CHUNKING_REQUESTED_EVENT_TYPE:
            raise RuntimeError("chunking event failed")
        return await original_create(self, **kwargs)

    monkeypatch.setattr(OutboxRepository, "create", failing_event)
    try:
        with pytest.raises(RuntimeError, match="chunking event failed"):
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)
        async with session_factory() as session:
            count = await session.scalar(
                select(func.count())
                .select_from(ContentExtraction)
                .where(ContentExtraction.knowledge_item_id == item.id)
            )
        assert count == 0
        assert await _events_for(session_factory, event_type=CHUNKING_REQUESTED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_rebuild_visibility_and_multiple_versions(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    spec_v1 = _spec(target=3, max_tokens=4, overlap=0)
    spec_v2 = ChunkingSpec(
        strategy_version=2,
        config=ChunkingConfig(target_tokens=2, max_tokens=3, overlap_tokens=0),
    )
    monkeypatch.setitem(CHUNKING_SPECS, ("recursive", 2), spec_v2)
    extraction, item, user_id = await _create_extraction(
        session_factory,
        content="alpha beta\n\ngamma delta",
    )
    entered = threading.Event()
    release = threading.Event()
    original_compute = ContentChunkingService._compute_chunks

    def paused_compute(snapshot: Any, spec: ChunkingSpec) -> Any:
        if spec.strategy_version == 2:
            entered.set()
            release.wait(timeout=5)
        return original_compute(snapshot, spec)

    try:
        first = await _chunk(session_factory, extraction.id, item.id, spec=spec_v1)
        assert first.outcome is ContentChunkingOutcome.CREATED
        assert first.chunk_set_id is not None

        async with session_factory() as session:
            active = await ContentChunkSetRepository(session).get_active_for_extraction(
                extraction.id
            )
        assert active is not None and active.id == first.chunk_set_id

        monkeypatch.setattr(
            ContentChunkingService,
            "_compute_chunks",
            staticmethod(paused_compute),
        )
        task = asyncio.create_task(_chunk(session_factory, extraction.id, item.id, spec=spec_v2))
        for _ in range(400):
            if entered.is_set():
                break
            await asyncio.sleep(0.005)
        assert entered.is_set()

        try:
            async with session_factory() as session:
                active_during = await ContentChunkSetRepository(session).get_active_for_extraction(
                    extraction.id
                )
                history_during = await ContentChunkSetRepository(session).list_by_extraction(
                    extraction.id
                )
            assert active_during is not None
            assert active_during.id == first.chunk_set_id
            assert [row.id for row in history_during] == [first.chunk_set_id]
        finally:
            release.set()
        second = await asyncio.wait_for(task, timeout=5)

        assert second.outcome is ContentChunkingOutcome.CREATED
        assert second.chunk_set_id is not None
        async with session_factory() as session:
            active_after = await ContentChunkSetRepository(session).get_active_for_extraction(
                extraction.id
            )
            history_after = await ContentChunkSetRepository(session).list_by_extraction(
                extraction.id
            )
        assert active_after is not None
        assert active_after.id == second.chunk_set_id
        assert active_after.strategy_version == 2
        assert {row.id for row in history_after} == {
            first.chunk_set_id,
            second.chunk_set_id,
        }
        v1_chunks = await _chunks_for(session_factory, first.chunk_set_id)
        v2_chunks = await _chunks_for(session_factory, second.chunk_set_id)
        assert v1_chunks and v2_chunks
        assert all(
            chunk.content == "alpha beta\n\ngamma delta"[chunk.start_char : chunk.end_char]
            for chunk in v1_chunks
        )
    finally:
        release.set()
        await _cleanup(session_factory, user_id=user_id)


@pytest.mark.parametrize("bad_hash", ["A" * 64, "a" * 63, "0" * 64, "not-a-hash"])
async def test_invalid_source_content_hash_is_terminal(
    session_factory: SessionFactory,
    bad_hash: str,
) -> None:
    extraction, item, user_id = await _create_extraction(
        session_factory,
        content="alpha beta",
        content_hash=bad_hash,
    )
    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert exc_info.value.code == CHUNKING_SOURCE_INVALID
        assert await _sets_for(session_factory, extraction.id) == []
        assert await _events_for(session_factory, event_type=CONTENT_CHUNKED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_knowledge_item_change_between_read_and_write_is_retryable(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)
    original = ContentExtractionRepository.get_for_update

    async def changed(
        self: ContentExtractionRepository,
        extraction_id: uuid.UUID,
    ) -> ContentExtraction | None:
        row = await original(self, extraction_id)
        if row is not None:
            row.knowledge_item_id = uuid.uuid4()
        return row

    monkeypatch.setattr(ContentExtractionRepository, "get_for_update", changed)
    try:
        with pytest.raises(RetryableChunkingError) as exc_info:
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert exc_info.value.code == CHUNKING_SOURCE_CHANGED
        assert await _sets_for(session_factory, extraction.id) == []
        assert await _events_for(session_factory, event_type=CONTENT_CHUNKED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)


async def test_chunk_count_mismatch_rolls_back_set_and_event(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction, item, user_id = await _create_extraction(session_factory)

    async def wrong_count(self: ContentChunkRepository, chunk_set_id: uuid.UUID) -> int:
        return 0

    monkeypatch.setattr(ContentChunkRepository, "count_for_set", wrong_count)
    try:
        with pytest.raises(RuntimeError, match="expected .* chunks"):
            await _chunk(session_factory, extraction.id, item.id, spec=_spec())
        assert await _sets_for(session_factory, extraction.id) == []
        async with session_factory() as session:
            assert await session.scalar(select(func.count()).select_from(ContentChunk)) == 0
        assert await _events_for(session_factory, event_type=CONTENT_CHUNKED_EVENT_TYPE) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)
