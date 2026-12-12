import asyncio
import uuid
from hashlib import sha256
from typing import Any

import pytest
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.user import User
from memory_vault.repositories.content_extractions import ContentExtractionRepository

SessionFactory = async_sessionmaker[AsyncSession]

_CONTENT = "extracted content"
_CONTENT_HASH = sha256(_CONTENT.encode("utf-8")).hexdigest()


def _hash(content: str) -> str:
    return sha256(content.encode("utf-8")).hexdigest()


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


async def _create_knowledge_item(session_factory: SessionFactory) -> KnowledgeItem:
    async with session_factory() as session:
        user = User(
            telegram_user_id=_unique_telegram_id(),
            first_name="Extraction",
        )
        session.add(user)
        await session.flush()

        item = KnowledgeItem(
            user_id=user.id,
            source_type=KnowledgeSourceType.URL,
            source_id=uuid.uuid4(),
            title="source item",
            content="source item content",
            content_hash=_hash("source item content"),
            status=KnowledgeItemStatus.PENDING,
        )
        session.add(item)
        await session.commit()
        await session.refresh(item)

    return item


async def _cleanup(session_factory: SessionFactory, *, user_id: uuid.UUID) -> None:
    async with session_factory() as session:
        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()


async def _count(session_factory: SessionFactory, *, item_id: uuid.UUID) -> int:
    async with session_factory() as session:
        total = await session.scalar(
            select(func.count())
            .select_from(ContentExtraction)
            .where(ContentExtraction.knowledge_item_id == item_id)
        )

    return int(total or 0)


async def _create_terminal(
    repo: ContentExtractionRepository,
    knowledge_item_id: uuid.UUID,
    *,
    status: ExtractionStatus = ExtractionStatus.SUCCESS,
    extractor_type: ExtractorType = ExtractorType.TEXT,
    extractor_version: int = 1,
    title: str | None = "extracted title",
    content: str | None = _CONTENT,
    content_hash: str | None = _CONTENT_HASH,
    extraction_metadata: dict[str, Any] | None = None,
    empty_reason: str | None = None,
) -> ContentExtraction | None:
    if status is ExtractionStatus.EMPTY:
        title = None
        content = None
        content_hash = None
        if empty_reason is None:
            empty_reason = "EMPTY_TEXT"

    return await repo.create_terminal_if_absent(
        knowledge_item_id=knowledge_item_id,
        extractor_type=extractor_type,
        extractor_version=extractor_version,
        status=status,
        title=title,
        content=content,
        content_hash=content_hash,
        extraction_metadata=extraction_metadata if extraction_metadata is not None else {},
        empty_reason=empty_reason,
    )


async def test_get_terminal_returns_terminal_rows_only(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    try:
        async with session_factory() as session:
            repo = ContentExtractionRepository(session)
            success = await _create_terminal(repo, item.id)
            empty = await _create_terminal(
                repo,
                item.id,
                status=ExtractionStatus.EMPTY,
                extractor_type=ExtractorType.WEB_PAGE,
                extractor_version=2,
            )
            failed = await repo.create_failed(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
                error_code="EXTRACTION_FAILED",
                error_message="boom",
            )
            await session.commit()

        assert success is not None
        assert empty is not None
        assert failed is not None

        async with session_factory() as session:
            repo = ContentExtractionRepository(session)
            found_success = await repo.get_terminal(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
            )
            found_empty = await repo.get_terminal(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.WEB_PAGE,
                extractor_version=2,
            )
            missing_version = await repo.get_terminal(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=2,
            )
            missing_type = await repo.get_terminal(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.PDF,
                extractor_version=1,
            )
            missing_item = await repo.get_terminal(
                knowledge_item_id=uuid.uuid4(),
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
            )

        assert found_success is not None
        assert found_success.id == success.id
        assert found_success.status == ExtractionStatus.SUCCESS

        assert found_empty is not None
        assert found_empty.id == empty.id
        assert found_empty.status == ExtractionStatus.EMPTY

        # The FAILED row shares (item, TEXT, 1) but must not be returned.
        assert failed.status == ExtractionStatus.FAILED
        assert missing_version is None
        assert missing_type is None
        assert missing_item is None
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_create_terminal_if_absent_inserts_once(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    try:
        async with session_factory() as session:
            repo = ContentExtractionRepository(session)
            first = await _create_terminal(repo, item.id)
            second = await _create_terminal(
                repo,
                item.id,
                content="second content",
                content_hash=_hash("second content"),
            )
            await session.commit()

        assert first is not None
        assert second is None
        assert await _count(session_factory, item_id=item.id) == 1

        async with session_factory() as session:
            stored = await ContentExtractionRepository(session).get_terminal(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
            )

        assert stored is not None
        assert stored.id == first.id
        assert stored.content == _CONTENT
        assert stored.content_hash == _CONTENT_HASH
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_create_terminal_if_absent_rejects_failed_status(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    try:
        async with session_factory() as session:
            repo = ContentExtractionRepository(session)

            with pytest.raises(ValueError, match="SUCCESS or EMPTY"):
                await repo.create_terminal_if_absent(
                    knowledge_item_id=item.id,
                    extractor_type=ExtractorType.TEXT,
                    extractor_version=1,
                    status=ExtractionStatus.FAILED,
                    title=None,
                    content=None,
                    content_hash=None,
                    extraction_metadata={},
                    empty_reason=None,
                )

        assert await _count(session_factory, item_id=item.id) == 0
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_create_failed_accumulates_rows(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    try:
        async with session_factory() as session:
            repo = ContentExtractionRepository(session)
            first = await repo.create_failed(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
                error_code="EXTRACTION_FAILED",
                error_message="boom",
            )
            second = await repo.create_failed(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
                error_code="EXTRACTION_FAILED",
                error_message="boom again",
            )
            await session.commit()

        assert first.id != second.id
        assert first.status == ExtractionStatus.FAILED
        assert first.title is None
        assert first.content is None
        assert first.content_hash is None
        assert first.extraction_metadata == {}
        assert first.empty_reason is None
        assert first.error_code == "EXTRACTION_FAILED"
        assert first.error_message == "boom"
        assert second.error_message == "boom again"

        assert await _count(session_factory, item_id=item.id) == 2

        async with session_factory() as session:
            terminal = await ContentExtractionRepository(session).get_terminal(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
            )

        assert terminal is None
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_create_failed_allows_null_extractor_fields(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    try:
        async with session_factory() as session:
            repo = ContentExtractionRepository(session)
            failed = await repo.create_failed(
                knowledge_item_id=item.id,
                extractor_type=None,
                extractor_version=None,
                error_code="ENQUEUE_FAILED",
                error_message=None,
            )
            await session.commit()

        assert failed.extractor_type is None
        assert failed.extractor_version is None
        assert failed.error_code == "ENQUEUE_FAILED"
        assert failed.error_message is None
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_create_terminal_round_trips_metadata(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)
    metadata = {
        "links": ["https://example.com/page"],
        "nested": {"count": 2},
    }

    try:
        async with session_factory() as session:
            repo = ContentExtractionRepository(session)
            created = await _create_terminal(repo, item.id, extraction_metadata=metadata)
            await session.commit()

        assert created is not None

        async with session_factory() as session:
            stored = await session.get(ContentExtraction, created.id)
            raw = (
                await session.execute(
                    text("SELECT metadata FROM content_extractions WHERE id = :id"),
                    {"id": created.id},
                )
            ).scalar_one()

        assert stored is not None
        assert stored.extraction_metadata == metadata
        assert raw == metadata
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_concurrent_terminal_inserts_create_one_row(
    engine: AsyncEngine,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    item = await _create_knowledge_item(session_factory)
    barrier = asyncio.Barrier(2)

    async def _call() -> ContentExtraction | None:
        async with session_factory() as session:
            async with session.begin():
                await asyncio.wait_for(barrier.wait(), timeout=5)
                return await _create_terminal(
                    ContentExtractionRepository(session),
                    item.id,
                )

    try:
        results = await asyncio.gather(_call(), _call())

        assert sum(result is not None for result in results) == 1
        assert sum(result is None for result in results) == 1
        assert await _count(session_factory, item_id=item.id) == 1

        async with session_factory() as session:
            stored = await ContentExtractionRepository(session).get_terminal(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
            )

        assert stored is not None
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_distinct_versions_and_types_coexist(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    try:
        async with session_factory() as session:
            repo = ContentExtractionRepository(session)
            v1 = await _create_terminal(repo, item.id, extractor_version=1)
            v2 = await _create_terminal(
                repo,
                item.id,
                extractor_version=2,
                content="v2 content",
                content_hash=_hash("v2 content"),
            )
            web = await _create_terminal(
                repo,
                item.id,
                extractor_type=ExtractorType.WEB_PAGE,
                extractor_version=1,
            )
            await session.commit()

        assert v1 is not None
        assert v2 is not None
        assert web is not None
        assert await _count(session_factory, item_id=item.id) == 3
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_empty_after_success_conflicts(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    try:
        async with session_factory() as session:
            repo = ContentExtractionRepository(session)
            success = await _create_terminal(repo, item.id)
            empty = await _create_terminal(
                repo,
                item.id,
                status=ExtractionStatus.EMPTY,
            )
            await session.commit()

        assert success is not None
        assert empty is None
        assert await _count(session_factory, item_id=item.id) == 1

        async with session_factory() as session:
            stored = await ContentExtractionRepository(session).get_terminal(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
            )

        assert stored is not None
        assert stored.id == success.id
        assert stored.status == ExtractionStatus.SUCCESS
    finally:
        await _cleanup(session_factory, user_id=item.user_id)
