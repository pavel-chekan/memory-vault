import asyncio
import hashlib
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from fakes.pdf import make_text_pdf
from fakes.storage import FakeObjectStorage
from fakes.telegram import FakeTelegramFileDownloader
from memory_vault.content import normalize
from memory_vault.content.extraction import ExtractionStatus, ExtractorType
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.models.user import User
from memory_vault.schemas.source_files import TelegramDocumentCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.content_extraction import EXTRACTION_REQUESTED_EVENT_TYPE
from memory_vault.services.source_files import (
    SOURCE_FILE_RECEIVED_EVENT_TYPE,
    SourceFileService,
)
from memory_vault.workers.handlers import create_outbox_handlers
from memory_vault.workers.outbox_worker import OutboxWorker

PDF_BYTES = make_text_pdf(["Hello Memory Vault"])
MAX_OBJECT_BYTES = 20 * 1024 * 1024


def _dir_entries(path: Path) -> list[Path]:
    return sorted(path.iterdir())


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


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


async def _cleanup(session_factory: Any, *, user_id: uuid.UUID) -> None:
    async with session_factory() as session:
        item_ids = list(
            (
                await session.scalars(
                    select(KnowledgeItem.id).where(KnowledgeItem.user_id == user_id)
                )
            ).all()
        )
        source_file_ids = list(
            (
                await session.scalars(select(SourceFile.id).where(SourceFile.user_id == user_id))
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
            await session.execute(
                delete(ContentExtraction).where(ContentExtraction.knowledge_item_id.in_(item_ids))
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
            *source_file_ids,
            *extraction_ids,
            *chunk_set_ids,
            *embedding_set_ids,
        ]
        if aggregate_ids:
            await session.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
            )
        if item_ids:
            await session.execute(delete(KnowledgeItem).where(KnowledgeItem.id.in_(item_ids)))
        await session.execute(delete(SourceFile).where(SourceFile.user_id == user_id))
        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()


async def test_source_file_end_to_end_registration_storage_and_pdf_extraction(
    engine: AsyncEngine,
    tmp_path: Path,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    storage = FakeObjectStorage()
    downloader = FakeTelegramFileDownloader(payload=PDF_BYTES)
    handlers = create_outbox_handlers(
        session_factory,
        storage=storage,
        telegram_downloader=downloader,
        max_object_bytes=MAX_OBJECT_BYTES,
        temp_dir=tmp_path,
    )
    worker = OutboxWorker(
        session_factory,
        handlers=handlers,
        worker_id="source-file-e2e-worker",
        batch_size=1,
        lease_duration_seconds=60,
        heartbeat_interval_seconds=0.05,
        max_attempts=3,
        poll_interval=1.0,
    )

    async with session_factory() as session:
        source_file = await SourceFileService(session).register_incoming_document(_document_data())

    assert source_file is not None
    user_id = source_file.user_id

    try:
        assert _dir_entries(tmp_path) == []

        first_pass = await asyncio.wait_for(worker.run_once(), timeout=5)

        assert first_pass == 1
        assert downloader.file_ids == [source_file.telegram_file_id]

        async with session_factory() as session:
            received_events = list(
                (
                    await session.scalars(
                        select(OutboxEvent).where(
                            OutboxEvent.event_type == SOURCE_FILE_RECEIVED_EVENT_TYPE,
                            OutboxEvent.aggregate_id == source_file.id,
                        )
                    )
                ).all()
            )

        assert len(received_events) == 1
        assert received_events[0].status == OutboxEventStatus.PROCESSED
        assert received_events[0].last_error is None

        async with session_factory() as session:
            stored = await session.get(SourceFile, source_file.id)
            item = await session.scalar(
                select(KnowledgeItem).where(
                    KnowledgeItem.source_type == KnowledgeSourceType.PDF,
                    KnowledgeItem.source_id == source_file.id,
                )
            )
            assert stored is not None
            assert item is not None
            item_id = item.id
            item_content_before = item.content
            item_hash_before = item.content_hash
            item_title_before = item.title
            item_status_before = item.status

            extraction_events = list(
                (
                    await session.scalars(
                        select(OutboxEvent).where(
                            OutboxEvent.event_type == EXTRACTION_REQUESTED_EVENT_TYPE,
                            OutboxEvent.aggregate_id == item_id,
                        )
                    )
                ).all()
            )

        assert stored.status is SourceFileStatus.STORED
        assert stored.detected_mime_type == "application/pdf"
        assert stored.actual_size_bytes == len(PDF_BYTES)
        assert stored.sha256 == hashlib.sha256(PDF_BYTES).hexdigest()
        assert storage.objects[source_file.storage_key].data == PDF_BYTES

        expected_content = f"source_file:{source_file.id}"
        assert item.user_id == user_id
        assert item.source_type is KnowledgeSourceType.PDF
        assert item.source_id == source_file.id
        assert item.content == expected_content
        assert item.content_hash == normalize(expected_content).content_hash
        assert item.title == "Report.pdf"
        assert item.status is KnowledgeItemStatus.PENDING
        assert len(extraction_events) == 1
        assert extraction_events[0].status == OutboxEventStatus.PENDING
        assert extraction_events[0].payload == {"knowledge_item_id": str(item_id)}
        assert _dir_entries(tmp_path) == []

        second_pass = await asyncio.wait_for(worker.run_once(), timeout=5)

        assert second_pass == 1

        async with session_factory() as session:
            stored_event = await session.get(OutboxEvent, extraction_events[0].id)
            rows = list(
                (
                    await session.scalars(
                        select(ContentExtraction).where(
                            ContentExtraction.knowledge_item_id == item_id
                        )
                    )
                ).all()
            )
            item_after = await session.get(KnowledgeItem, item_id)

        assert stored_event is not None
        assert stored_event.status == OutboxEventStatus.PROCESSED
        assert stored_event.last_error is None

        assert len(rows) == 1
        row = rows[0]
        expected = normalize("Hello Memory Vault")
        assert row.status is ExtractionStatus.SUCCESS
        assert row.extractor_type is ExtractorType.PDF
        assert row.extractor_version == 1
        assert row.content == expected.content
        assert row.content_hash == expected.content_hash
        assert row.title == "Report.pdf"
        assert row.extraction_metadata["page_count"] == 1
        assert row.error_code is None
        assert row.error_message is None

        assert item_after is not None
        assert item_after.content == item_content_before
        assert item_after.content_hash == item_hash_before
        assert item_after.title == item_title_before
        assert item_after.status is item_status_before is KnowledgeItemStatus.PENDING
        assert _dir_entries(tmp_path) == []
    finally:
        await _cleanup(session_factory, user_id=user_id)
