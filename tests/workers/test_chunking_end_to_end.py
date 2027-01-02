import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest_asyncio
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from fakes.pdf import make_text_pdf
from fakes.storage import FakeObjectStorage
from fakes.telegram import FakeTelegramFileDownloader
from memory_vault.content.chunking import CURRENT_CHUNKING_SPEC
from memory_vault.content.embeddings import DEFAULT_EMBEDDING_SPEC
from memory_vault.content.extraction import ExtractionStatus, ExtractorType
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.models.user import User
from memory_vault.repositories.content_chunks import (
    ContentChunkRepository,
    ContentChunkSetRepository,
)
from memory_vault.schemas.source_files import TelegramDocumentCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.chunking_rebuild import (
    RebuildReport,
    enqueue_missing_chunking_requests,
)
from memory_vault.services.content_chunking import (
    CHUNKING_REQUESTED_EVENT_TYPE,
    CONTENT_CHUNKED_EVENT_TYPE,
    CONTENT_EXTRACTION_AGGREGATE_TYPE,
)
from memory_vault.services.content_embedding import (
    EMBEDDING_REQUESTED_EVENT_TYPE,
    EMBEDDINGS_COMPLETED_EVENT_TYPE,
    build_embedding_requested_payload,
)
from memory_vault.services.content_extraction import EXTRACTION_REQUESTED_EVENT_TYPE
from memory_vault.services.source_files import (
    SOURCE_FILE_RECEIVED_EVENT_TYPE,
    SourceFileService,
)
from memory_vault.workers.handlers import create_outbox_handlers
from memory_vault.workers.outbox_worker import OutboxWorker

SessionFactory = async_sessionmaker[AsyncSession]

MAX_OBJECT_BYTES = 20 * 1024 * 1024


def _dir_entries(path: Path) -> list[Path]:
    return sorted(path.iterdir())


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
    session_factory: SessionFactory, *, storage: FakeObjectStorage, tmp_path: Path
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
        worker_id="chunking-e2e-worker",
        batch_size=10,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=3,
        poll_interval=1.0,
    )


async def test_full_pdf_source_to_chunking_ack_end_to_end(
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
        async with session_factory() as session:
            source_event = await session.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == SOURCE_FILE_RECEIVED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == source_file.id,
                )
            )
            stored_source = await session.get(SourceFile, source_file.id)
            item = await session.scalar(
                select(KnowledgeItem).where(
                    KnowledgeItem.source_id == source_file.id,
                    KnowledgeItem.source_type == KnowledgeSourceType.PDF,
                )
            )
        assert source_event is not None
        assert source_event.status == OutboxEventStatus.PROCESSED
        assert stored_source is not None
        assert stored_source.status == SourceFileStatus.STORED
        assert item is not None
        item_snapshot = (item.content, item.content_hash, item.status)

        assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1
        async with session_factory() as session:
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
            extraction_snapshot = (
                extraction.status,
                extraction.content,
                extraction.content_hash,
                extraction.title,
                extraction.extraction_metadata,
            )
        assert extraction_event is not None
        assert extraction_event.status == OutboxEventStatus.PROCESSED
        assert extraction is not None
        assert extraction.extractor_type is ExtractorType.PDF
        assert extraction.content is not None
        content = extraction.content

        assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1
        async with session_factory() as session:
            chunking_event = await session.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == CHUNKING_REQUESTED_EVENT_TYPE,
                    OutboxEvent.aggregate_id == extraction.id,
                )
            )
        assert chunking_event is not None
        assert chunking_event.status == OutboxEventStatus.PROCESSED
        assert chunking_event.aggregate_type == CONTENT_EXTRACTION_AGGREGATE_TYPE

        async with session_factory() as session:
            chunk_sets = await ContentChunkSetRepository(session).list_by_extraction(extraction.id)
        assert len(chunk_sets) == 1
        chunk_set = chunk_sets[0]
        assert chunk_set.config_hash == CURRENT_CHUNKING_SPEC.config_hash
        assert chunk_set.source_content_hash == extraction.content_hash
        assert chunk_set.source_title == extraction.title
        assert chunk_set.source_metadata == extraction.extraction_metadata
        assert chunk_set.chunk_count >= 2

        async with session_factory() as session:
            chunks = await ContentChunkRepository(session).list_for_set(chunk_set.id)
        assert len(chunks) == chunk_set.chunk_count
        for chunk in chunks:
            assert chunk.content == content[chunk.start_char : chunk.end_char]
            assert chunk.content_hash == _hash(chunk.content)
            assert chunk.page_start is not None
            assert chunk.page_end is not None
            assert chunk.page_start >= 1
            assert chunk.page_end >= chunk.page_start
            page_numbers = chunk.chunk_metadata["page_numbers"]
            assert page_numbers == list(range(min(page_numbers), max(page_numbers) + 1))
            assert page_numbers[0] == chunk.page_start
            assert page_numbers[-1] == chunk.page_end
        assert chunks[0].page_start == 1
        assert chunks[0].page_end == 1
        assert chunks[-1].page_end == 2
        assert any(tuple(chunk.chunk_metadata["page_numbers"]) == (1, 2) for chunk in chunks)

        async with session_factory() as session:
            completion_events = list(
                (
                    await session.scalars(
                        select(OutboxEvent).where(
                            OutboxEvent.event_type == CONTENT_CHUNKED_EVENT_TYPE,
                            OutboxEvent.aggregate_id == chunk_set.id,
                        )
                    )
                ).all()
            )
        assert len(completion_events) == 1
        completion = completion_events[0]
        assert completion.status == OutboxEventStatus.PENDING
        assert completion.payload["chunk_set_id"] == str(chunk_set.id)
        assert completion.payload["content_extraction_id"] == str(extraction.id)
        assert completion.payload["knowledge_item_id"] == str(item.id)
        assert completion.payload["chunk_count"] == chunk_set.chunk_count
        assert completion.payload["total_tokens"] == chunk_set.total_tokens

        async with session_factory() as session:
            embedding_events = list(
                (
                    await session.scalars(
                        select(OutboxEvent).where(
                            OutboxEvent.event_type == EMBEDDING_REQUESTED_EVENT_TYPE,
                            OutboxEvent.aggregate_id == chunk_set.id,
                        )
                    )
                ).all()
            )
        assert len(embedding_events) == 1
        embedding_event = embedding_events[0]
        assert embedding_event.status == OutboxEventStatus.PENDING
        assert embedding_event.payload == build_embedding_requested_payload(
            chunk_set_id=chunk_set.id,
            content_extraction_id=extraction.id,
            knowledge_item_id=item.id,
            chunk_count=chunk_set.chunk_count,
            spec=DEFAULT_EMBEDDING_SPEC,
        )

        assert await asyncio.wait_for(worker.run_once(), timeout=10) == 2
        async with session_factory() as session:
            ack_after = await session.get(OutboxEvent, completion.id)
            embedding_after = await session.get(OutboxEvent, embedding_event.id)
            item_after = await session.get(KnowledgeItem, item.id)
            extraction_after = await session.get(ContentExtraction, extraction.id)
        assert ack_after is not None
        assert ack_after.status == OutboxEventStatus.PROCESSED
        assert embedding_after is not None
        assert embedding_after.status == OutboxEventStatus.PROCESSED
        async with session_factory() as session:
            embedding_sets = list(
                (
                    await session.scalars(
                        select(ChunkEmbeddingSet).where(
                            ChunkEmbeddingSet.chunk_set_id == chunk_set.id
                        )
                    )
                ).all()
            )
        assert len(embedding_sets) == 1
        assert embedding_sets[0].completed_at is not None
        assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1
        async with session_factory() as session:
            embedding_completions = list(
                (
                    await session.scalars(
                        select(OutboxEvent).where(
                            OutboxEvent.event_type == EMBEDDINGS_COMPLETED_EVENT_TYPE,
                            OutboxEvent.aggregate_id == embedding_sets[0].id,
                        )
                    )
                ).all()
            )
        assert len(embedding_completions) == 1
        assert embedding_completions[0].status == OutboxEventStatus.PROCESSED
        assert item_after is not None
        assert (item_after.content, item_after.content_hash, item_after.status) == item_snapshot
        assert extraction_after is not None
        assert (
            extraction_after.status,
            extraction_after.content,
            extraction_after.content_hash,
            extraction_after.title,
            extraction_after.extraction_metadata,
        ) == extraction_snapshot
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_ids=[user_id])


@pytest_asyncio.fixture
async def legacy_extraction(
    engine: AsyncEngine,
) -> AsyncIterator[tuple[SessionFactory, ContentExtraction, User]]:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    content = "# Legacy\n\nalpha beta gamma delta"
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
        await session.commit()
        await session.refresh(user)
        await session.refresh(extraction)
    try:
        yield session_factory, extraction, user
    finally:
        await _cleanup(session_factory, user_ids=[user.id])


async def test_legacy_extraction_rebuild_then_worker_and_second_rebuild_noop(
    legacy_extraction: tuple[SessionFactory, ContentExtraction, User],
    tmp_path: Path,
) -> None:
    session_factory, extraction, _user = legacy_extraction
    storage = FakeObjectStorage()

    first_report = await enqueue_missing_chunking_requests(
        session_factory,
        CURRENT_CHUNKING_SPEC,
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
        chunk_sets = await ContentChunkSetRepository(session).list_by_extraction(extraction.id)
    assert len(chunk_sets) == 1
    chunk_set = chunk_sets[0]
    async with session_factory() as session:
        chunks = await ContentChunkRepository(session).list_for_set(chunk_set.id)
        completion = await session.scalar(
            select(OutboxEvent).where(
                OutboxEvent.event_type == CONTENT_CHUNKED_EVENT_TYPE,
                OutboxEvent.aggregate_id == chunk_set.id,
            )
        )
    assert chunks
    assert chunks[0].content.startswith("# Legacy")
    assert completion is not None
    assert completion.status == OutboxEventStatus.PENDING

    assert await asyncio.wait_for(worker.run_once(), timeout=10) == 2
    async with session_factory() as session:
        completion_after = await session.get(OutboxEvent, completion.id)
    assert completion_after is not None
    assert completion_after.status == OutboxEventStatus.PROCESSED
    assert await asyncio.wait_for(worker.run_once(), timeout=10) == 1

    second_report = await enqueue_missing_chunking_requests(
        session_factory,
        CURRENT_CHUNKING_SPEC,
    )
    assert second_report == RebuildReport(
        scanned=0,
        enqueued=0,
        skipped_existing=0,
        skipped_pending=0,
    )
    async with session_factory() as session:
        event_count = len(
            list(
                (
                    await session.scalars(
                        select(OutboxEvent).where(
                            OutboxEvent.event_type == CHUNKING_REQUESTED_EVENT_TYPE,
                            OutboxEvent.aggregate_id == extraction.id,
                        )
                    )
                ).all()
            )
        )
    assert event_count == 1
    assert _dir_entries(tmp_path) == []
