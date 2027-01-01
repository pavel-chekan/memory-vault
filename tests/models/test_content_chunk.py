import hashlib
import uuid
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.content_chunk import ContentChunk
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.models.user import User

SessionFactory = async_sessionmaker[AsyncSession]


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def _create_set(session_factory: SessionFactory) -> ContentChunkSet:
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Chunk")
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
            chunk_count=1,
            total_tokens=1,
            source_content_hash="d" * 64,
            source_title=None,
            source_metadata={},
        )
        session.add(chunk_set)
        await session.commit()
        await session.refresh(chunk_set)
    return chunk_set


def _values(chunk_set_id: uuid.UUID, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "chunk_set_id": chunk_set_id,
        "chunk_index": 0,
        "content": "hello",
        "content_hash": _hash("hello"),
        "token_count": 1,
        "start_char": 0,
        "end_char": 5,
        "page_start": None,
        "page_end": None,
        "heading_path": [],
        "chunk_metadata": {},
    }
    values.update(overrides)
    return values


async def _expect_integrity_error(
    session_factory: SessionFactory,
    chunk: ContentChunk,
) -> None:
    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(chunk)
                await session.flush()


async def test_roundtrip_all_fields(session_factory: SessionFactory) -> None:
    chunk_set = await _create_set(session_factory)

    async with session_factory() as session:
        chunk = ContentChunk(
            **_values(
                chunk_set.id,
                page_start=1,
                page_end=2,
                heading_path=[{"level": 1, "text": "Title"}],
                chunk_metadata={"page_numbers": [1, 2]},
            )
        )
        session.add(chunk)
        await session.commit()
        await session.refresh(chunk)

    assert chunk.id is not None
    assert chunk.chunk_set_id == chunk_set.id
    assert chunk.chunk_index == 0
    assert chunk.content == "hello"
    assert chunk.content_hash == _hash("hello")
    assert chunk.token_count == 1
    assert chunk.start_char == 0
    assert chunk.end_char == 5
    assert chunk.page_start == 1
    assert chunk.page_end == 2
    assert chunk.heading_path == [{"level": 1, "text": "Title"}]
    assert chunk.chunk_metadata == {"page_numbers": [1, 2]}
    assert chunk.created_at is not None
    assert chunk.updated_at is not None


async def test_defaults_for_heading_path_and_metadata(
    session_factory: SessionFactory,
) -> None:
    chunk_set = await _create_set(session_factory)
    values = _values(chunk_set.id)
    values.pop("heading_path")
    values.pop("chunk_metadata")

    async with session_factory() as session:
        chunk = ContentChunk(**values)
        session.add(chunk)
        await session.commit()
        await session.refresh(chunk)

    assert chunk.heading_path == []
    assert chunk.chunk_metadata == {}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunk_index", -1),
        ("content", ""),
        ("content", "hi"),
        ("start_char", -1),
        ("start_char", 5),
        ("end_char", 0),
        ("token_count", -1),
        ("content_hash", "A" * 64),
        ("content_hash", "a" * 63),
        ("page_start", 1),
        ("page_end", 2),
        ("page_start", 0),
        ("page_start", 3),
        ("heading_path", {"level": 1}),
        ("chunk_metadata", []),
    ],
)
async def test_check_constraints_reject_invalid_rows(
    session_factory: SessionFactory,
    field: str,
    value: Any,
) -> None:
    chunk_set = await _create_set(session_factory)
    overrides: dict[str, Any] = {field: value}
    if field == "page_start" and value == 0:
        overrides["page_end"] = 5
    if field == "page_start" and value == 3:
        overrides["page_end"] = 2

    await _expect_integrity_error(
        session_factory,
        ContentChunk(**_values(chunk_set.id, **overrides)),
    )


async def test_content_length_must_match_span(session_factory: SessionFactory) -> None:
    chunk_set = await _create_set(session_factory)

    await _expect_integrity_error(
        session_factory,
        ContentChunk(**_values(chunk_set.id, content="hi", content_hash=_hash("hi"))),
    )


async def test_unique_set_index(session_factory: SessionFactory) -> None:
    chunk_set = await _create_set(session_factory)
    async with session_factory() as session:
        session.add(ContentChunk(**_values(chunk_set.id)))
        await session.commit()

    await _expect_integrity_error(session_factory, ContentChunk(**_values(chunk_set.id)))


async def test_deleting_set_cascades_chunks(session_factory: SessionFactory) -> None:
    chunk_set = await _create_set(session_factory)
    async with session_factory() as session:
        session.add(ContentChunk(**_values(chunk_set.id)))
        await session.commit()

    async with session_factory() as session:
        stored = await session.get(ContentChunkSet, chunk_set.id)
        assert stored is not None
        await session.delete(stored)
        await session.commit()

    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(ContentChunk)) == 0
