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

_VALID_CONFIG_HASH = "a" * 64
_VALID_SOURCE_HASH = "b" * 64


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def _create_parents(
    session_factory: SessionFactory,
) -> tuple[ContentExtraction, KnowledgeItem]:
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Chunk")
        session.add(user)
        await session.flush()
        item = KnowledgeItem(
            user_id=user.id,
            source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
            source_id=uuid.uuid4(),
            title="item",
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
            title="Extraction title",
            content="extracted content",
            content_hash=_hash("extracted content"),
            extraction_metadata={"links": []},
        )
        session.add(extraction)
        await session.commit()
        await session.refresh(extraction)
        await session.refresh(item)
    return extraction, item


def _values(extraction: ContentExtraction, item: KnowledgeItem, **overrides: Any) -> dict[str, Any]:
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
        "config_hash": _VALID_CONFIG_HASH,
        "chunk_count": 1,
        "total_tokens": 10,
        "source_content_hash": _VALID_SOURCE_HASH,
        "source_title": "Title",
        "source_metadata": {"pages": []},
    }
    values.update(overrides)
    return values


async def _expect_integrity_error(
    session_factory: SessionFactory,
    chunk_set: ContentChunkSet,
) -> None:
    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(chunk_set)
                await session.flush()


async def test_roundtrip_all_fields(session_factory: SessionFactory) -> None:
    extraction, item = await _create_parents(session_factory)

    async with session_factory() as session:
        chunk_set = ContentChunkSet(**_values(extraction, item))
        session.add(chunk_set)
        await session.commit()
        await session.refresh(chunk_set)

    assert chunk_set.id is not None
    assert chunk_set.content_extraction_id == extraction.id
    assert chunk_set.knowledge_item_id == item.id
    assert chunk_set.strategy_name == "recursive"
    assert chunk_set.strategy_version == 1
    assert chunk_set.tokenizer_name == "whitespace"
    assert chunk_set.tokenizer_version == 1
    assert chunk_set.target_tokens == 400
    assert chunk_set.max_tokens == 600
    assert chunk_set.overlap_tokens == 50
    assert chunk_set.config_hash == _VALID_CONFIG_HASH
    assert chunk_set.chunk_count == 1
    assert chunk_set.total_tokens == 10
    assert chunk_set.source_content_hash == _VALID_SOURCE_HASH
    assert chunk_set.source_title == "Title"
    assert chunk_set.source_metadata == {"pages": []}
    assert chunk_set.created_at is not None
    assert chunk_set.updated_at is not None


async def test_source_metadata_defaults_to_empty_object(
    session_factory: SessionFactory,
) -> None:
    extraction, item = await _create_parents(session_factory)
    values = _values(extraction, item)
    values.pop("source_metadata")

    async with session_factory() as session:
        chunk_set = ContentChunkSet(**values)
        session.add(chunk_set)
        await session.commit()
        await session.refresh(chunk_set)

    assert chunk_set.source_metadata == {}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("strategy_version", 0),
        ("tokenizer_version", 0),
        ("target_tokens", 0),
        ("max_tokens", 399),
        ("overlap_tokens", -1),
        ("overlap_tokens", 400),
        ("strategy_name", ""),
        ("tokenizer_name", ""),
        ("config_hash", "A" * 64),
        ("config_hash", "a" * 63),
        ("config_hash", "g" * 64),
        ("source_content_hash", "not-a-hash"),
        ("chunk_count", 0),
        ("total_tokens", -1),
        ("source_metadata", []),
    ],
)
async def test_check_constraints_reject_invalid_rows(
    session_factory: SessionFactory,
    field: str,
    value: Any,
) -> None:
    extraction, item = await _create_parents(session_factory)

    await _expect_integrity_error(
        session_factory,
        ContentChunkSet(**_values(extraction, item, **{field: value})),
    )


async def test_unique_extraction_config_hash(session_factory: SessionFactory) -> None:
    extraction, item = await _create_parents(session_factory)
    async with session_factory() as session:
        first = ContentChunkSet(**_values(extraction, item))
        session.add(first)
        await session.commit()

    await _expect_integrity_error(
        session_factory,
        ContentChunkSet(**_values(extraction, item)),
    )


async def test_deleting_extraction_cascades_set_and_chunks(
    session_factory: SessionFactory,
) -> None:
    extraction, item = await _create_parents(session_factory)
    async with session_factory() as session:
        chunk_set = ContentChunkSet(**_values(extraction, item))
        session.add(chunk_set)
        await session.flush()
        chunk = ContentChunk(
            chunk_set_id=chunk_set.id,
            chunk_index=0,
            content="hello",
            content_hash=_hash("hello"),
            token_count=1,
            start_char=0,
            end_char=5,
            heading_path=[],
            chunk_metadata={},
        )
        session.add(chunk)
        await session.commit()
        set_id = chunk_set.id

    async with session_factory() as session:
        stored_extraction = await session.get(ContentExtraction, extraction.id)
        assert stored_extraction is not None
        await session.delete(stored_extraction)
        await session.commit()

    async with session_factory() as session:
        sets = await session.scalar(select(func.count()).select_from(ContentChunkSet))
        chunks = await session.scalar(select(func.count()).select_from(ContentChunk))
        assert sets == 0
        assert chunks == 0
        assert await session.get(ContentChunkSet, set_id) is None


async def test_deleting_knowledge_item_cascades_set_and_chunks(
    session_factory: SessionFactory,
) -> None:
    extraction, item = await _create_parents(session_factory)
    async with session_factory() as session:
        chunk_set = ContentChunkSet(**_values(extraction, item))
        session.add(chunk_set)
        await session.flush()
        session.add(
            ContentChunk(
                chunk_set_id=chunk_set.id,
                chunk_index=0,
                content="hello",
                content_hash=_hash("hello"),
                token_count=1,
                start_char=0,
                end_char=5,
                heading_path=[],
                chunk_metadata={},
            )
        )
        await session.commit()

    async with session_factory() as session:
        stored_item = await session.get(KnowledgeItem, item.id)
        assert stored_item is not None
        await session.delete(stored_item)
        await session.commit()

    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(ContentChunkSet)) == 0
        assert await session.scalar(select(func.count()).select_from(ContentChunk)) == 0
