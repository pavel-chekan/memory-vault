import hashlib
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.chunk_embedding import ChunkEmbedding
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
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


async def _create_chunk(session_factory: SessionFactory) -> ContentChunk:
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
        extraction = ContentExtraction(
            knowledge_item_id=item.id,
            extractor_type=ExtractorType.TEXT,
            extractor_version=1,
            status=ExtractionStatus.SUCCESS,
            content="hello",
            content_hash=_hash("hello"),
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
            source_content_hash=_hash("hello"),
            source_title=None,
            source_metadata={},
        )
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
        await session.refresh(chunk)
        await session.refresh(chunk_set)
    assert chunk.chunk_set_id == chunk_set.id
    return chunk


def _values(chunk_set_id: uuid.UUID, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "chunk_set_id": chunk_set_id,
        "provider": "deterministic",
        "model": "deterministic-v1",
        "dimensions": 3,
        "spec_hash": "a" * 64,
    }
    values.update(overrides)
    return values


async def test_roundtrip_all_fields_and_defaults(session_factory: SessionFactory) -> None:
    chunk = await _create_chunk(session_factory)
    completed_at = datetime.now(UTC)

    async with session_factory() as session:
        embedding_set = ChunkEmbeddingSet(
            **_values(
                chunk.chunk_set_id,
                completed_at=completed_at,
            )
        )
        session.add(embedding_set)
        await session.commit()
        await session.refresh(embedding_set)

    assert embedding_set.id is not None
    assert embedding_set.chunk_set_id == chunk.chunk_set_id
    assert embedding_set.provider == "deterministic"
    assert embedding_set.model == "deterministic-v1"
    assert embedding_set.dimensions == 3
    assert embedding_set.spec_hash == "a" * 64
    assert embedding_set.completed_at == completed_at
    assert embedding_set.created_at is not None
    assert embedding_set.updated_at is not None

    async with session_factory() as session:
        incomplete = ChunkEmbeddingSet(**_values(chunk.chunk_set_id, spec_hash="d" * 64))
        session.add(incomplete)
        await session.commit()
        await session.refresh(incomplete)
    assert incomplete.completed_at is None


async def test_unique_identity_constraint(session_factory: SessionFactory) -> None:
    chunk = await _create_chunk(session_factory)
    async with session_factory() as session:
        session.add(ChunkEmbeddingSet(**_values(chunk.chunk_set_id)))
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(ChunkEmbeddingSet(**_values(chunk.chunk_set_id)))
                await session.flush()


@pytest.mark.parametrize(
    "overrides",
    [
        {"provider": ""},
        {"model": ""},
        {"dimensions": 0},
        {"dimensions": -3},
        {"spec_hash": "A" * 64},
        {"spec_hash": "a" * 63},
    ],
)
async def test_check_constraints_reject_invalid_values(
    session_factory: SessionFactory,
    overrides: dict[str, Any],
) -> None:
    chunk = await _create_chunk(session_factory)
    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(ChunkEmbeddingSet(**_values(chunk.chunk_set_id, **overrides)))
                await session.flush()


async def test_deleting_chunk_set_cascades_embedding_sets(
    session_factory: SessionFactory,
) -> None:
    chunk = await _create_chunk(session_factory)
    async with session_factory() as session:
        embedding_set = ChunkEmbeddingSet(**_values(chunk.chunk_set_id))
        session.add(embedding_set)
        await session.commit()
        embedding_set_id = embedding_set.id

    async with session_factory() as session:
        await session.execute(
            delete(ContentChunkSet).where(ContentChunkSet.id == chunk.chunk_set_id)
        )
        await session.commit()
        remaining_sets = await session.scalar(
            select(func.count())
            .select_from(ChunkEmbeddingSet)
            .where(ChunkEmbeddingSet.id == embedding_set_id)
        )
        remaining_embeddings = await session.scalar(
            select(func.count()).select_from(ChunkEmbedding)
        )
    assert remaining_sets == 0
    assert remaining_embeddings == 0
