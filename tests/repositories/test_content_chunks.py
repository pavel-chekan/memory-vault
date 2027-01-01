import asyncio
import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.models.user import User
from memory_vault.repositories.content_chunks import (
    ContentChunkRepository,
    ContentChunkSetRepository,
)
from memory_vault.repositories.content_extractions import ContentExtractionRepository

SessionFactory = async_sessionmaker[AsyncSession]


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def _create_parents(
    session_factory: SessionFactory,
) -> tuple[User, KnowledgeItem, ContentExtraction]:
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Repo")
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
            content="extracted content",
            content_hash=_hash("extracted content"),
            extraction_metadata={},
        )
        session.add(extraction)
        await session.commit()
        await session.refresh(user)
        await session.refresh(item)
        await session.refresh(extraction)
    return user, item, extraction


def _set_kwargs(
    extraction: ContentExtraction, item: KnowledgeItem, **overrides: Any
) -> dict[str, Any]:
    values: dict[str, Any] = {
        "content_extraction_id": extraction.id,
        "knowledge_item_id": item.id,
        "strategy_name": "recursive",
        "strategy_version": 1,
        "tokenizer_name": "whitespace",
        "tokenizer_version": 1,
        "target_tokens": 400,
        "max_tokens": 600,
        "overlap_tokens": 50,
        "config_hash": "a" * 64,
        "chunk_count": 1,
        "total_tokens": 1,
        "source_content_hash": "b" * 64,
        "source_title": "Title",
        "source_metadata": {},
    }
    values.update(overrides)
    return values


async def _create_set(
    session_factory: SessionFactory,
    extraction: ContentExtraction,
    item: KnowledgeItem,
    **overrides: Any,
) -> ContentChunkSet:
    async with session_factory() as session:
        chunk_set = await ContentChunkSetRepository(session).create_if_absent(
            **_set_kwargs(extraction, item, **overrides)
        )
        await session.commit()
        assert chunk_set is not None
        await session.refresh(chunk_set)
    return chunk_set


async def _cleanup(session_factory: Any, *, user_id: uuid.UUID) -> None:
    async with session_factory() as session:
        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()


async def test_create_if_absent_and_identity_lookup(session_factory: SessionFactory) -> None:
    user, item, extraction = await _create_parents(session_factory)

    async with session_factory() as session:
        repo = ContentChunkSetRepository(session)
        created = await repo.create_if_absent(**_set_kwargs(extraction, item))
        await session.commit()

        assert created is not None
        assert created.config_hash == "a" * 64
        by_id = await repo.get_by_id(created.id)
        by_identity = await repo.get_by_identity(extraction.id, "a" * 64)

    assert by_id is not None
    assert by_id.id == created.id
    assert by_identity is not None
    assert by_identity.id == created.id
    assert by_identity.source_metadata == {}

    async with session_factory() as session:
        duplicate = await ContentChunkSetRepository(session).create_if_absent(
            **_set_kwargs(extraction, item)
        )
        await session.commit()

    assert duplicate is None


async def test_active_set_and_history_ordering(session_factory: SessionFactory) -> None:
    user, item, extraction = await _create_parents(session_factory)
    older_v1 = await _create_set(
        session_factory,
        extraction,
        item,
        strategy_version=1,
        config_hash="a" * 64,
    )
    older_v2 = await _create_set(
        session_factory,
        extraction,
        item,
        strategy_version=2,
        config_hash="b" * 64,
    )
    now = datetime.now(UTC)
    async with session_factory() as session:
        await session.execute(
            update(ContentChunkSet).where(ContentChunkSet.id == older_v1.id).values(created_at=now)
        )
        await session.execute(
            update(ContentChunkSet)
            .where(ContentChunkSet.id == older_v2.id)
            .values(created_at=now - timedelta(hours=1))
        )
        await session.commit()

    async with session_factory() as session:
        repo = ContentChunkSetRepository(session)
        active = await repo.get_active_for_extraction(extraction.id)
        history = await repo.list_by_extraction(extraction.id)

    assert active is not None
    assert active.id == older_v2.id
    assert {row.id for row in history} == {older_v1.id, older_v2.id}


async def test_active_set_breaks_created_at_ties_by_id(
    session_factory: SessionFactory,
) -> None:
    user, item, extraction = await _create_parents(session_factory)
    first = await _create_set(session_factory, extraction, item, config_hash="a" * 64)
    second = await _create_set(session_factory, extraction, item, config_hash="b" * 64)
    same_time = datetime.now(UTC)
    async with session_factory() as session:
        await session.execute(
            update(ContentChunkSet)
            .where(ContentChunkSet.id.in_([first.id, second.id]))
            .values(created_at=same_time)
        )
        await session.commit()

    async with session_factory() as session:
        active = await ContentChunkSetRepository(session).get_active_for_extraction(extraction.id)

    assert active is not None
    assert active.id == max(first.id, second.id)


async def test_active_and_identity_return_none_when_absent(
    session_factory: SessionFactory,
) -> None:
    user, _item, extraction = await _create_parents(session_factory)
    async with session_factory() as session:
        repo = ContentChunkSetRepository(session)
        assert await repo.get_by_id(uuid.uuid4()) is None
        assert await repo.get_by_identity(extraction.id, "f" * 64) is None
        assert await repo.get_active_for_extraction(extraction.id) is None


async def test_content_chunk_insert_many_and_list_ordering(
    session_factory: SessionFactory,
) -> None:
    user, item, extraction = await _create_parents(session_factory)
    chunk_set = await _create_set(session_factory, extraction, item)

    async with session_factory() as session:
        repo = ContentChunkRepository(session)
        inserted = await repo.insert_many(
            [
                {
                    "chunk_set_id": chunk_set.id,
                    "chunk_index": 2,
                    "content": "third",
                    "content_hash": _hash("third"),
                    "token_count": 1,
                    "start_char": 12,
                    "end_char": 17,
                    "page_start": None,
                    "page_end": None,
                    "heading_path": [],
                    "chunk_metadata": {"page_numbers": []},
                },
                {
                    "chunk_set_id": chunk_set.id,
                    "chunk_index": 0,
                    "content": "first",
                    "content_hash": _hash("first"),
                    "token_count": 1,
                    "start_char": 0,
                    "end_char": 5,
                    "page_start": 1,
                    "page_end": 1,
                    "heading_path": [{"level": 1, "text": "H"}],
                    "metadata": {"page_numbers": [1]},
                },
                {
                    "chunk_set_id": chunk_set.id,
                    "chunk_index": 1,
                    "content": "second",
                    "content_hash": _hash("second"),
                    "token_count": 1,
                    "start_char": 6,
                    "end_char": 12,
                    "page_start": None,
                    "page_end": None,
                    "heading_path": [],
                    "chunk_metadata": {},
                },
            ]
        )
        await session.commit()
        rows = await repo.list_for_set(chunk_set.id)
        count = await repo.count_for_set(chunk_set.id)

    assert inserted == 3
    assert count == 3
    assert [row.chunk_index for row in rows] == [0, 1, 2]
    assert [row.content for row in rows] == ["first", "second", "third"]
    assert rows[0].id is not None
    assert rows[0].chunk_metadata == {"page_numbers": [1]}
    assert rows[0].heading_path == [{"level": 1, "text": "H"}]
    assert rows[2].chunk_metadata == {"page_numbers": []}


async def test_insert_many_empty_returns_zero(session_factory: SessionFactory) -> None:
    async with session_factory() as session:
        assert await ContentChunkRepository(session).insert_many([]) == 0


async def test_insert_many_duplicate_index_raises_integrity_error(
    session_factory: SessionFactory,
) -> None:
    user, item, extraction = await _create_parents(session_factory)
    chunk_set = await _create_set(session_factory, extraction, item)
    async with session_factory() as session:
        await ContentChunkRepository(session).insert_many(
            [
                {
                    "chunk_set_id": chunk_set.id,
                    "chunk_index": 0,
                    "content": "one",
                    "content_hash": _hash("one"),
                    "token_count": 1,
                    "start_char": 0,
                    "end_char": 3,
                    "heading_path": [],
                    "chunk_metadata": {},
                }
            ]
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                await ContentChunkRepository(session).insert_many(
                    [
                        {
                            "chunk_set_id": chunk_set.id,
                            "chunk_index": 0,
                            "content": "again",
                            "content_hash": _hash("again"),
                            "token_count": 1,
                            "start_char": 0,
                            "end_char": 5,
                            "heading_path": [],
                            "chunk_metadata": {},
                        }
                    ]
                )


async def test_extraction_repository_get_by_id_and_for_update(
    session_factory: SessionFactory,
) -> None:
    user, _item, extraction = await _create_parents(session_factory)
    async with session_factory() as session:
        repo = ContentExtractionRepository(session)
        by_id = await repo.get_by_id(extraction.id)
        locked = await repo.get_for_update(extraction.id)
        missing_id = await repo.get_by_id(uuid.uuid4())
        missing_lock = await repo.get_for_update(uuid.uuid4())

    assert by_id is not None
    assert by_id.id == extraction.id
    assert locked is not None
    assert locked.id == extraction.id
    assert missing_id is None
    assert missing_lock is None


async def test_concurrent_create_if_absent_produces_one_row(engine: AsyncEngine) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    user = None
    try:
        async with session_factory() as session:
            user = User(telegram_user_id=_unique_telegram_id(), first_name="Race")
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
                content="extracted content",
                content_hash=_hash("extracted content"),
                extraction_metadata={},
            )
            session.add(extraction)
            await session.commit()
            await session.refresh(user)
            await session.refresh(item)
            await session.refresh(extraction)

        barrier = asyncio.Barrier(2)
        kwargs = _set_kwargs(extraction, item)

        async def create() -> ContentChunkSet | None:
            async with session_factory() as session:
                await barrier.wait()
                row = await ContentChunkSetRepository(session).create_if_absent(**kwargs)
                await session.commit()
                return row

        results = await asyncio.gather(create(), create())

        assert sum(row is not None for row in results) == 1
        async with session_factory() as session:
            count = await session.scalar(select(func.count()).select_from(ContentChunkSet))
        assert count == 1
    finally:
        if user is not None:
            await _cleanup(session_factory, user_id=user.id)
