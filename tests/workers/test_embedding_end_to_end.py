import asyncio
import hashlib
import math
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from fakes.pdf import make_text_pdf
from fakes.storage import FakeObjectStorage
from fakes.telegram import FakeTelegramFileDownloader
from memory_vault.content.embeddings import (
    DEFAULT_EMBEDDING_SPEC,
    DeterministicEmbeddingProvider,
    embed_query_vector,
)
from memory_vault.content.extraction import ExtractionStatus, ExtractorType
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk import ContentChunk
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.source_file import SourceFile
from memory_vault.models.user import User
from memory_vault.repositories.chunk_embeddings import (
    ChunkEmbeddingRepository,
    ChunkEmbeddingSetRepository,
)
from memory_vault.repositories.content_chunks import (
    ContentChunkRepository,
    ContentChunkSetRepository,
)
from memory_vault.schemas.source_files import TelegramDocumentCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.chunking_rebuild import enqueue_missing_chunking_requests
from memory_vault.services.content_chunking import (
    CHUNKING_REQUESTED_EVENT_TYPE,
    CONTENT_CHUNKED_EVENT_TYPE,
    CURRENT_CHUNKING_SPEC,
)
from memory_vault.services.content_embedding import (
    EMBEDDING_REQUESTED_EVENT_TYPE,
    EMBEDDINGS_COMPLETED_EVENT_TYPE,
    build_embedding_requested_payload,
    build_embeddings_completed_payload,
)
from memory_vault.services.content_extraction import EXTRACTION_REQUESTED_EVENT_TYPE
from memory_vault.services.embedding_rebuild import (
    RebuildReport,
    enqueue_missing_embedding_requests,
)
from memory_vault.services.source_files import (
    SOURCE_FILE_RECEIVED_EVENT_TYPE,
    SourceFileService,
)
from memory_vault.workers.handlers import create_outbox_handlers
from memory_vault.workers.outbox_worker import OutboxWorker

SessionFactory = async_sessionmaker[AsyncSession]
MAX_OBJECT_BYTES = 20 * 1024 * 1024


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _long_pdf_bytes() -> bytes:
    page_one = " ".join(f"alpha{i}" for i in range(230))
    page_two = " ".join(f"beta{i}" for i in range(230))
    return make_text_pdf([page_one, page_two])


PDF_BYTES = _long_pdf_bytes()


def _document_data() -> TelegramDocumentCreate:
    return TelegramDocumentCreate(
        telegram_update_id=_unique_telegram_id(),
        telegram_chat_id=_unique_telegram_id(),
        telegram_message_id=_unique_telegram_id(),
        file_id="telegram-file-id",
        file_unique_id=uuid.uuid4().hex[:32],
        original_filename="Report.pdf",
        declared_mime_type="application/pdf",
        declared_size_bytes=len(PDF_BYTES),
        user=TelegramUserCreate(
            telegram_user_id=_unique_telegram_id(),
            first_name="Alice",
        ),
    )


async def _cleanup(session_factory: Any, *, user_ids: list[uuid.UUID]) -> None:
    if not user_ids:
        return
    async with session_factory() as session:
        item_ids = list(
            (
                await session.scalars(
                    select(KnowledgeItem.id).where(KnowledgeItem.user_id.in_(user_ids))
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
            aggregate_ids.extend(extraction_ids)
            aggregate_ids.extend(chunk_set_ids)
            aggregate_ids.extend(embedding_set_ids)
        source_ids = list(
            (
                await session.scalars(select(SourceFile.id).where(SourceFile.user_id.in_(user_ids)))
            ).all()
        )
        aggregate_ids.extend(source_ids)
        if aggregate_ids:
            await session.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
            )
        await session.execute(delete(User).where(User.id.in_(user_ids)))
        await session.commit()


def _worker(
    session_factory: SessionFactory,
    *,
    storage: FakeObjectStorage,
    tmp_path: Path,
) -> OutboxWorker:
    return OutboxWorker(
        session_factory,
        handlers=create_outbox_handlers(
            session_factory,
            storage=storage,
            telegram_downloader=FakeTelegramFileDownloader(payload=PDF_BYTES),
            max_object_bytes=MAX_OBJECT_BYTES,
            temp_dir=tmp_path,
        ),
        worker_id="embedding-e2e-worker",
        batch_size=10,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=3,
        poll_interval=1.0,
    )


async def _event_for(
    session_factory: SessionFactory,
    *,
    event_type: str,
    aggregate_id: uuid.UUID,
) -> OutboxEvent | None:
    async with session_factory() as session:
        return await session.scalar(
            select(OutboxEvent).where(
                OutboxEvent.event_type == event_type,
                OutboxEvent.aggregate_id == aggregate_id,
            )
        )


async def _search_top_chunk(
    session_factory: SessionFactory,
    *,
    chunk_text: str,
) -> tuple[uuid.UUID, float]:
    provider = DeterministicEmbeddingProvider(DEFAULT_EMBEDDING_SPEC)
    query_vector = await embed_query_vector(provider, chunk_text)
    async with session_factory() as session:
        matches = await ChunkEmbeddingRepository(session).search_similar(
            spec=DEFAULT_EMBEDDING_SPEC,
            query_embedding=query_vector,
            limit=5,
        )
    assert matches
    return matches[0].chunk_id, matches[0].similarity


async def test_full_pdf_source_to_embeddings_and_search_end_to_end(
    engine: AsyncEngine,
    tmp_path: Path,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    storage = FakeObjectStorage()
    async with session_factory() as session:
        source_file = await SourceFileService(session).register_incoming_document(_document_data())
    assert source_file is not None
    user_id = source_file.user_id
    worker = _worker(session_factory, storage=storage, tmp_path=tmp_path)

    try:
        assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1
        assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1
        assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1

        async with session_factory() as session:
            source_event = await session.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == SOURCE_FILE_RECEIVED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == source_file.id,
                )
            )
            item = await session.scalar(
                select(KnowledgeItem).where(
                    KnowledgeItem.source_id == source_file.id,
                    KnowledgeItem.source_type == KnowledgeSourceType.PDF,
                )
            )
            assert item is not None
            extraction_event = await session.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == EXTRACTION_REQUESTED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == item.id,
                )
            )
            extraction = await session.scalar(
                select(ContentExtraction).where(
                    ContentExtraction.knowledge_item_id == item.id,
                    ContentExtraction.status == ExtractionStatus.SUCCESS,
                )
            )
            assert extraction is not None
            chunking_event = await session.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == CHUNKING_REQUESTED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == extraction.id,
                )
            )
            chunk_sets = await ContentChunkSetRepository(session).list_by_extraction(extraction.id)
        assert source_event is not None
        assert source_event.status == OutboxEventStatus.PROCESSED
        assert extraction_event is not None
        assert extraction_event.status == OutboxEventStatus.PROCESSED
        assert extraction.extractor_type is ExtractorType.PDF
        assert chunking_event is not None
        assert chunking_event.status == OutboxEventStatus.PROCESSED
        assert len(chunk_sets) == 1
        chunk_set = chunk_sets[0]
        assert chunk_set.config_hash == CURRENT_CHUNKING_SPEC.config_hash
        assert chunk_set.chunk_count >= 2

        async with session_factory() as session:
            chunks = await ContentChunkRepository(session).list_for_set(chunk_set.id)
            content_chunked = await session.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == CONTENT_CHUNKED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == chunk_set.id,
                )
            )
            embedding_requested = await session.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == EMBEDDING_REQUESTED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == chunk_set.id,
                )
            )
        assert len(chunks) == chunk_set.chunk_count
        assert content_chunked is not None
        assert embedding_requested is not None
        assert content_chunked.status == OutboxEventStatus.PENDING
        assert embedding_requested.status == OutboxEventStatus.PENDING
        assert embedding_requested.payload == build_embedding_requested_payload(
            chunk_set_id=chunk_set.id,
            content_extraction_id=extraction.id,
            knowledge_item_id=item.id,
            chunk_count=chunk_set.chunk_count,
            spec=DEFAULT_EMBEDDING_SPEC,
        )

        assert await asyncio.wait_for(worker.run_once(), timeout=10) == 2
        async with session_factory() as session:
            content_chunked_after = await session.get(OutboxEvent, content_chunked.id)
            embedding_requested_after = await session.get(OutboxEvent, embedding_requested.id)
            embedding_sets = await ChunkEmbeddingSetRepository(session).list_by_chunk_set(
                chunk_set.id
            )
        assert content_chunked_after is not None
        assert content_chunked_after.status == OutboxEventStatus.PROCESSED
        assert embedding_requested_after is not None
        assert embedding_requested_after.status == OutboxEventStatus.PROCESSED
        assert len(embedding_sets) == 1
        embedding_set = embedding_sets[0]
        assert embedding_set.completed_at is not None
        assert embedding_set.provider == DEFAULT_EMBEDDING_SPEC.provider
        assert embedding_set.model == DEFAULT_EMBEDDING_SPEC.canonical_model
        assert embedding_set.dimensions == DEFAULT_EMBEDDING_SPEC.dimensions
        assert embedding_set.spec_hash == DEFAULT_EMBEDDING_SPEC.spec_hash

        async with session_factory() as session:
            embeddings = await ChunkEmbeddingRepository(session).list_for_set(embedding_set.id)
            completions = list(
                (
                    await session.scalars(
                        select(OutboxEvent).where(
                            OutboxEvent.event_type == EMBEDDINGS_COMPLETED_EVENT_TYPE,
                            OutboxEvent.aggregate_id == embedding_set.id,
                        )
                    )
                ).all()
            )
        assert len(embeddings) == len(chunks)
        assert {row.chunk_id for row in embeddings} == {chunk.id for chunk in chunks}
        for row in embeddings:
            assert row.dimensions == DEFAULT_EMBEDDING_SPEC.dimensions
            assert len(row.embedding) == DEFAULT_EMBEDDING_SPEC.dimensions
            assert all(math.isfinite(value) for value in row.embedding)
        chunk_by_id = {chunk.id: chunk for chunk in chunks}
        for row in embeddings:
            assert row.chunk_content_hash == chunk_by_id[row.chunk_id].content_hash
        assert len(completions) == 1
        completion = completions[0]
        assert completion.status == OutboxEventStatus.PENDING
        assert completion.payload == build_embeddings_completed_payload(
            chunk_embedding_set_id=embedding_set.id,
            chunk_set_id=chunk_set.id,
            content_extraction_id=extraction.id,
            knowledge_item_id=item.id,
            chunk_count=chunk_set.chunk_count,
            spec=DEFAULT_EMBEDDING_SPEC,
        )

        assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1
        completion_after = await _event_for(
            session_factory,
            event_type=EMBEDDINGS_COMPLETED_EVENT_TYPE,
            aggregate_id=embedding_set.id,
        )
        assert completion_after is not None
        assert completion_after.status == OutboxEventStatus.PROCESSED

        target = next(chunk for chunk in chunks if len(chunk.content) <= 8000)
        top_chunk_id, similarity = await _search_top_chunk(
            session_factory,
            chunk_text=target.content,
        )
        assert top_chunk_id == target.id
        assert similarity == pytest.approx(1.0)
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_ids=[user_id])


def _dir_entries(path: Path) -> list[Path]:
    return sorted(path.iterdir())


@pytest_asyncio.fixture
async def legacy_chunk_set(
    engine: AsyncEngine,
) -> AsyncIterator[tuple[SessionFactory, ContentChunkSet, list[ContentChunk], User]]:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Legacy")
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
        content = "# Legacy\n\nalpha beta gamma delta"
        extraction = ContentExtraction(
            knowledge_item_id=item.id,
            extractor_type=ExtractorType.TEXT,
            extractor_version=1,
            status=ExtractionStatus.SUCCESS,
            title="Legacy title",
            content=content,
            content_hash=_hash(content),
            extraction_metadata={"links": []},
        )
        session.add(extraction)
        await session.flush()
        chunk_set = ContentChunkSet(
            content_extraction_id=extraction.id,
            knowledge_item_id=item.id,
            strategy_name=CURRENT_CHUNKING_SPEC.strategy_name,
            strategy_version=CURRENT_CHUNKING_SPEC.strategy_version,
            tokenizer_name=CURRENT_CHUNKING_SPEC.tokenizer_name,
            tokenizer_version=CURRENT_CHUNKING_SPEC.tokenizer_version,
            target_tokens=CURRENT_CHUNKING_SPEC.config.target_tokens,
            max_tokens=CURRENT_CHUNKING_SPEC.config.max_tokens,
            overlap_tokens=CURRENT_CHUNKING_SPEC.config.overlap_tokens,
            config_hash=CURRENT_CHUNKING_SPEC.config_hash,
            chunk_count=1,
            total_tokens=2,
            source_content_hash=_hash(content),
            source_title="Legacy title",
            source_metadata={},
        )
        session.add(chunk_set)
        await session.flush()
        chunk = ContentChunk(
            chunk_set_id=chunk_set.id,
            chunk_index=0,
            content=content,
            content_hash=_hash(content),
            token_count=2,
            start_char=0,
            end_char=len(content),
            heading_path=[{"level": 1, "text": "Legacy"}],
            chunk_metadata={},
        )
        session.add(chunk)
        await session.commit()
        await session.refresh(chunk_set)
        await session.refresh(chunk)
    try:
        yield session_factory, chunk_set, [chunk], user
    finally:
        await _cleanup(session_factory, user_ids=[user.id])


async def test_legacy_chunk_set_embedding_rebuild_worker_and_searchable(
    legacy_chunk_set: tuple[SessionFactory, ContentChunkSet, list[ContentChunk], User],
    tmp_path: Path,
) -> None:
    session_factory, chunk_set, chunks, _user = legacy_chunk_set
    storage = FakeObjectStorage()

    chunking_report = await enqueue_missing_chunking_requests(
        session_factory,
        CURRENT_CHUNKING_SPEC,
    )
    assert chunking_report.scanned == 0
    assert chunking_report.enqueued == 0

    first_report = await enqueue_missing_embedding_requests(
        session_factory,
        DEFAULT_EMBEDDING_SPEC,
    )
    assert first_report == RebuildReport(
        scanned=1,
        enqueued=1,
        skipped_existing=0,
        skipped_pending=0,
    )

    worker = _worker(session_factory, storage=storage, tmp_path=tmp_path)
    assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1

    async with session_factory() as session:
        embedding_sets = await ChunkEmbeddingSetRepository(session).list_by_chunk_set(chunk_set.id)
        request_event = await session.scalar(
            select(OutboxEvent).where(
                OutboxEvent.event_type == EMBEDDING_REQUESTED_EVENT_TYPE,
                OutboxEvent.aggregate_id == chunk_set.id,
            )
        )
    assert request_event is not None
    assert request_event.status == OutboxEventStatus.PROCESSED
    assert len(embedding_sets) == 1
    assert embedding_sets[0].completed_at is not None
    assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1
    async with session_factory() as session:
        completion = await session.scalar(
            select(OutboxEvent).where(
                OutboxEvent.event_type == EMBEDDINGS_COMPLETED_EVENT_TYPE,
                OutboxEvent.aggregate_id == embedding_sets[0].id,
            )
        )
        embeddings = await ChunkEmbeddingRepository(session).list_for_set(embedding_sets[0].id)
    assert completion is not None
    assert completion.status == OutboxEventStatus.PROCESSED
    assert len(embeddings) == 1
    assert embeddings[0].chunk_id == chunks[0].id

    top_chunk_id, similarity = await _search_top_chunk(
        session_factory,
        chunk_text=chunks[0].content,
    )
    assert top_chunk_id == chunks[0].id
    assert similarity == pytest.approx(1.0)

    second_report = await enqueue_missing_embedding_requests(
        session_factory,
        DEFAULT_EMBEDDING_SPEC,
    )
    assert second_report == RebuildReport(
        scanned=0,
        enqueued=0,
        skipped_existing=0,
        skipped_pending=0,
    )
    async with session_factory() as session:
        events = list(
            (
                await session.scalars(
                    select(OutboxEvent).where(
                        OutboxEvent.event_type == EMBEDDING_REQUESTED_EVENT_TYPE,
                        OutboxEvent.aggregate_id == chunk_set.id,
                    )
                )
            ).all()
        )
        embedding_set_count = await session.scalar(
            select(ChunkEmbeddingSet.id).where(ChunkEmbeddingSet.chunk_set_id == chunk_set.id)
        )
    assert len(events) == 1
    assert embedding_set_count is not None
    assert await asyncio.wait_for(worker.run_once(), timeout=10) == 0
    assert _dir_entries(tmp_path) == []
