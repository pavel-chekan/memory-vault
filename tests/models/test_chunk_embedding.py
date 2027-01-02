import hashlib
import uuid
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


async def _create_chunk_and_set(
    session_factory: SessionFactory,
    *,
    dimensions: int = 3,
) -> tuple[ContentChunk, ChunkEmbeddingSet]:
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
        await session.flush()
        embedding_set = ChunkEmbeddingSet(
            chunk_set_id=chunk_set.id,
            provider="deterministic",
            model="deterministic-v1",
            dimensions=dimensions,
            spec_hash="a" * 64,
        )
        session.add(embedding_set)
        await session.commit()
        await session.refresh(chunk)
        await session.refresh(embedding_set)
    return chunk, embedding_set


def _values(
    chunk: ContentChunk,
    embedding_set: ChunkEmbeddingSet,
    **overrides: Any,
) -> dict[str, Any]:
    values: dict[str, Any] = {
        "embedding_set_id": embedding_set.id,
        "chunk_id": chunk.id,
        "dimensions": 3,
        "embedding": [0.1, 0.2, 0.3],
        "chunk_content_hash": _hash("hello"),
    }
    values.update(overrides)
    return values


async def test_roundtrip_vector_and_timestamps(session_factory: SessionFactory) -> None:
    chunk, embedding_set = await _create_chunk_and_set(session_factory)

    async with session_factory() as session:
        embedding = ChunkEmbedding(**_values(chunk, embedding_set))
        session.add(embedding)
        await session.commit()
        await session.refresh(embedding)

    assert embedding.id is not None
    assert embedding.embedding_set_id == embedding_set.id
    assert embedding.chunk_id == chunk.id
    assert embedding.dimensions == 3
    assert embedding.embedding == pytest.approx([0.1, 0.2, 0.3])
    assert embedding.chunk_content_hash == _hash("hello")
    assert embedding.created_at is not None
    assert embedding.updated_at is not None


async def test_unique_chunk_per_set_constraint(session_factory: SessionFactory) -> None:
    chunk, embedding_set = await _create_chunk_and_set(session_factory)
    async with session_factory() as session:
        session.add(ChunkEmbedding(**_values(chunk, embedding_set)))
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(ChunkEmbedding(**_values(chunk, embedding_set)))
                await session.flush()


@pytest.mark.parametrize(
    "overrides",
    [
        {"dimensions": 0},
        {"dimensions": 2},
        {"embedding": [1.0, 2.0]},
        {"embedding": [1.0, 2.0, 3.0, 4.0]},
        {"chunk_content_hash": "A" * 64},
        {"chunk_content_hash": "a" * 63},
    ],
)
async def test_check_constraints_reject_invalid_values(
    session_factory: SessionFactory,
    overrides: dict[str, Any],
) -> None:
    chunk, embedding_set = await _create_chunk_and_set(session_factory)
    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(ChunkEmbedding(**_values(chunk, embedding_set, **overrides)))
                await session.flush()


async def test_vector_dims_mismatch_rejected_even_with_matching_dimensions_column(
    session_factory: SessionFactory,
) -> None:
    chunk, embedding_set = await _create_chunk_and_set(session_factory)
    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(
                    ChunkEmbedding(
                        **_values(
                            chunk,
                            embedding_set,
                            dimensions=3,
                            embedding=[1.0, 2.0],
                        )
                    )
                )
                await session.flush()


async def test_deleting_embedding_set_or_chunk_cascades_embeddings(
    session_factory: SessionFactory,
) -> None:
    chunk, embedding_set = await _create_chunk_and_set(session_factory)
    async with session_factory() as session:
        first = ChunkEmbedding(**_values(chunk, embedding_set))
        session.add(first)
        await session.commit()
        first_id = first.id

    async with session_factory() as session:
        await session.execute(delete(ChunkEmbedding).where(ChunkEmbedding.id == first_id))
        await session.commit()

    async with session_factory() as session:
        second = ChunkEmbedding(**_values(chunk, embedding_set))
        session.add(second)
        await session.commit()
        second_id = second.id

    async with session_factory() as session:
        await session.execute(
            delete(ChunkEmbeddingSet).where(ChunkEmbeddingSet.id == embedding_set.id)
        )
        await session.commit()
        assert (
            await session.scalar(
                select(func.count())
                .select_from(ChunkEmbedding)
                .where(ChunkEmbedding.id == second_id)
            )
            == 0
        )

    chunk2, embedding_set2 = await _create_chunk_and_set(session_factory)
    async with session_factory() as session:
        third = ChunkEmbedding(**_values(chunk2, embedding_set2))
        session.add(third)
        await session.commit()
        third_id = third.id

    async with session_factory() as session:
        await session.execute(delete(ContentChunk).where(ContentChunk.id == chunk2.id))
        await session.commit()
        assert (
            await session.scalar(
                select(func.count())
                .select_from(ChunkEmbedding)
                .where(ChunkEmbedding.id == third_id)
            )
            == 0
        )
