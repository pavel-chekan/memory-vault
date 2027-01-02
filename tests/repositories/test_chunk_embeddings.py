import asyncio
import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import pytest
from pgvector.sqlalchemy import VECTOR
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content.embeddings import (
    EmbeddingSpec,
    validate_query_vector,
)
from memory_vault.models.chunk_embedding import ChunkEmbedding
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk import ContentChunk
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.models.user import User
from memory_vault.repositories.chunk_embeddings import (
    ChunkEmbeddingRepository,
    ChunkEmbeddingSetRepository,
)

SessionFactory = async_sessionmaker[AsyncSession]
SPEC = EmbeddingSpec(provider="test", model="model-a", dimensions=3)


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Graph:
    user: User
    item: KnowledgeItem
    extraction: ContentExtraction
    chunk_set: ContentChunkSet
    chunks: list[ContentChunk]


async def _create_graph(
    session_factory: SessionFactory,
    *,
    contents: list[str] | None = None,
    strategy_version: int = 1,
    config_hash: str = "c" * 64,
) -> Graph:
    contents = contents or ["hello"]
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
            extractor_type="TEXT",
            extractor_version=1,
            status="SUCCESS",
            content="\n\n".join(contents),
            content_hash=_hash("\n\n".join(contents)),
            extraction_metadata={},
        )
        session.add(extraction)
        await session.flush()
        chunk_set = ContentChunkSet(
            content_extraction_id=extraction.id,
            knowledge_item_id=item.id,
            strategy_name="recursive",
            strategy_version=strategy_version,
            tokenizer_name="whitespace",
            tokenizer_version=1,
            target_tokens=400,
            max_tokens=600,
            overlap_tokens=50,
            config_hash=config_hash,
            chunk_count=len(contents),
            total_tokens=len(contents),
            source_content_hash=extraction.content_hash or _hash(""),
            source_title=None,
            source_metadata={},
        )
        session.add(chunk_set)
        await session.flush()
        chunks: list[ContentChunk] = []
        offset = 0
        for index, content in enumerate(contents):
            start = offset
            end = offset + len(content)
            offset = end + 2
            chunk = ContentChunk(
                chunk_set_id=chunk_set.id,
                chunk_index=index,
                content=content,
                content_hash=_hash(content),
                token_count=1,
                start_char=start,
                end_char=end,
                heading_path=[],
                chunk_metadata={},
            )
            session.add(chunk)
            await session.flush()
            chunks.append(chunk)
        await session.commit()
        await session.refresh(user)
        await session.refresh(item)
        await session.refresh(extraction)
        await session.refresh(chunk_set)
        for chunk in chunks:
            await session.refresh(chunk)
    return Graph(user=user, item=item, extraction=extraction, chunk_set=chunk_set, chunks=chunks)


async def _embed_graph(
    session_factory: SessionFactory,
    graph: Graph,
    *,
    spec: EmbeddingSpec = SPEC,
    vectors: list[list[float]] | None = None,
    completed: bool = True,
    stale_chunks: set[uuid.UUID] | None = None,
    dimensions_override: int | None = None,
) -> ChunkEmbeddingSet:
    vectors = vectors or [[1.0, 0.0, 0.0] for _ in graph.chunks]
    stale_chunks = stale_chunks or set()
    async with session_factory() as session:
        embedding_set = await ChunkEmbeddingSetRepository(session).create_if_absent(
            chunk_set_id=graph.chunk_set.id,
            provider=spec.provider,
            model=spec.canonical_model,
            dimensions=spec.dimensions,
            spec_hash=spec.spec_hash,
        )
        if embedding_set is None:
            embedding_set = await ChunkEmbeddingSetRepository(session).get_by_identity(
                graph.chunk_set.id,
                spec.spec_hash,
            )
        assert embedding_set is not None
        if completed:
            await ChunkEmbeddingSetRepository(session).mark_completed(
                embedding_set.id,
                datetime.now(UTC),
            )
        rows = [
            {
                "embedding_set_id": embedding_set.id,
                "chunk_id": chunk.id,
                "dimensions": dimensions_override or spec.dimensions,
                "embedding": vector,
                "chunk_content_hash": (
                    "f" * 64 if chunk.id in stale_chunks else chunk.content_hash
                ),
            }
            for chunk, vector in zip(graph.chunks, vectors, strict=True)
        ]
        await ChunkEmbeddingRepository(session).upsert_many(rows)
        await session.commit()
        await session.refresh(embedding_set)
    return embedding_set


async def _cleanup(
    session_factory: AsyncSession | async_sessionmaker[AsyncSession], *, user_id: uuid.UUID
) -> None:
    async with session_factory() as session:
        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()


async def test_create_if_absent_idempotent_and_lookup(
    session_factory: SessionFactory,
) -> None:
    graph = await _create_graph(session_factory)
    async with session_factory() as session:
        repo = ChunkEmbeddingSetRepository(session)
        first = await repo.create_if_absent(
            chunk_set_id=graph.chunk_set.id,
            provider=SPEC.provider,
            model=SPEC.canonical_model,
            dimensions=SPEC.dimensions,
            spec_hash=SPEC.spec_hash,
        )
        await session.commit()
        assert first is not None
        by_id = await repo.get_by_id(first.id)
        by_identity = await repo.get_by_identity(graph.chunk_set.id, SPEC.spec_hash)
        locked = await repo.get_for_update(first.id)
        missing_id = await repo.get_by_id(uuid.uuid4())
        missing_identity = await repo.get_by_identity(graph.chunk_set.id, "0" * 64)
        missing_lock = await repo.get_for_update(uuid.uuid4())

    assert by_id is not None and by_id.id == first.id
    assert by_identity is not None and by_identity.id == first.id
    assert locked is not None and locked.id == first.id
    assert missing_id is None
    assert missing_identity is None
    assert missing_lock is None

    async with session_factory() as session:
        again = await ChunkEmbeddingSetRepository(session).create_if_absent(
            chunk_set_id=graph.chunk_set.id,
            provider=SPEC.provider,
            model=SPEC.canonical_model,
            dimensions=SPEC.dimensions,
            spec_hash=SPEC.spec_hash,
        )
        await session.commit()
    assert again is None

    completed_at = datetime.now(UTC)
    async with session_factory() as session:
        sets = await ChunkEmbeddingSetRepository(session).list_by_chunk_set(graph.chunk_set.id)
        assert len(sets) == 1
        completed = await ChunkEmbeddingSetRepository(session).mark_completed(
            first.id, completed_at
        )
        assert completed is not None
        assert completed.completed_at == completed_at
        await session.commit()
    async with session_factory() as session:
        refreshed = await ChunkEmbeddingSetRepository(session).get_by_id(first.id)
    assert refreshed is not None and refreshed.completed_at == completed_at


async def test_concurrent_create_if_absent_produces_one_row(engine: AsyncEngine) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    graph = await _create_graph(session_factory)
    barrier = asyncio.Barrier(2)

    async def create() -> ChunkEmbeddingSet | None:
        async with session_factory() as session:
            await barrier.wait()
            row = await ChunkEmbeddingSetRepository(session).create_if_absent(
                chunk_set_id=graph.chunk_set.id,
                provider=SPEC.provider,
                model=SPEC.canonical_model,
                dimensions=SPEC.dimensions,
                spec_hash=SPEC.spec_hash,
            )
            await session.commit()
            return row

    try:
        results = await asyncio.gather(create(), create())
        assert sum(row is not None for row in results) == 1
        async with session_factory() as session:
            count = await session.scalar(
                select(func.count())
                .select_from(ChunkEmbeddingSet)
                .where(ChunkEmbeddingSet.chunk_set_id == graph.chunk_set.id)
            )
        assert count == 1
    finally:
        await _cleanup(session_factory, user_id=graph.user.id)


async def test_upsert_many_idempotent_and_repairs_drift(
    session_factory: SessionFactory,
) -> None:
    graph = await _create_graph(session_factory, contents=["hello", "world"])
    async with session_factory() as session:
        set_repo = ChunkEmbeddingSetRepository(session)
        embedding_set = await set_repo.create_if_absent(
            chunk_set_id=graph.chunk_set.id,
            provider=SPEC.provider,
            model=SPEC.canonical_model,
            dimensions=SPEC.dimensions,
            spec_hash=SPEC.spec_hash,
        )
        assert embedding_set is not None
        repo = ChunkEmbeddingRepository(session)
        first, second = graph.chunks
        row_one = {
            "embedding_set_id": embedding_set.id,
            "chunk_id": first.id,
            "dimensions": 3,
            "embedding": [1.0, 0.0, 0.0],
            "chunk_content_hash": first.content_hash,
        }
        row_two = {
            "embedding_set_id": embedding_set.id,
            "chunk_id": second.id,
            "dimensions": 3,
            "embedding": [0.0, 1.0, 0.0],
            "chunk_content_hash": second.content_hash,
        }
        await repo.upsert_many([row_one])
        await session.commit()

    async with session_factory() as session:
        repo = ChunkEmbeddingRepository(session)
        await repo.upsert_many([row_one])
        await session.commit()
    async with session_factory() as session:
        after_same = await ChunkEmbeddingRepository(session).list_for_set(embedding_set.id)
    assert len(after_same) == 1
    assert after_same[0].embedding == pytest.approx([1.0, 0.0, 0.0])

    async with session_factory() as session:
        repo = ChunkEmbeddingRepository(session)
        drifted = {**row_one, "embedding": [0.5, 0.5, 0.0], "chunk_content_hash": "e" * 64}
        await repo.upsert_many([drifted])
        await session.commit()
    async with session_factory() as session:
        repaired = await ChunkEmbeddingRepository(session).list_for_set(embedding_set.id)
    assert len(repaired) == 1
    assert repaired[0].embedding == pytest.approx([0.5, 0.5, 0.0])
    assert repaired[0].chunk_content_hash == "e" * 64

    async with session_factory() as session:
        repo = ChunkEmbeddingRepository(session)
        await repo.upsert_many([row_two])
        await session.commit()
    async with session_factory() as session:
        repo = ChunkEmbeddingRepository(session)
        both = await repo.list_for_set(embedding_set.id)
        assert {row.chunk_id for row in both} == {first.id, second.id}
        assert await repo.upsert_many([]) == 0


async def test_count_covered_checks_set_dimensions_and_hash(
    session_factory: SessionFactory,
) -> None:
    graph = await _create_graph(session_factory, contents=["hello", "world"])
    other = await _create_graph(session_factory, contents=["other"])
    embedding_set = await _embed_graph(session_factory, graph)
    await _embed_graph(session_factory, other)

    async with session_factory() as session:
        repo = ChunkEmbeddingRepository(session)
        assert (
            await repo.count_covered(
                embedding_set_id=embedding_set.id,
                chunk_set_id=graph.chunk_set.id,
                dimensions=SPEC.dimensions,
            )
            == 2
        )
        assert (
            await repo.count_covered(
                embedding_set_id=embedding_set.id,
                chunk_set_id=graph.chunk_set.id,
                dimensions=SPEC.dimensions + 1,
            )
            == 0
        )
        assert (
            await repo.count_covered(
                embedding_set_id=embedding_set.id,
                chunk_set_id=other.chunk_set.id,
                dimensions=SPEC.dimensions,
            )
            == 0
        )

    stale_graph = await _create_graph(session_factory, contents=["hello", "world"])
    await _embed_graph(
        session_factory,
        stale_graph,
        stale_chunks={stale_graph.chunks[0].id},
    )
    async with session_factory() as session:
        stale_set = await ChunkEmbeddingSetRepository(session).get_by_identity(
            stale_graph.chunk_set.id,
            SPEC.spec_hash,
        )
        assert stale_set is not None
        assert (
            await ChunkEmbeddingRepository(session).count_covered(
                embedding_set_id=stale_set.id,
                chunk_set_id=stale_graph.chunk_set.id,
                dimensions=SPEC.dimensions,
            )
            == 1
        )


async def test_search_similar_orders_by_cosine_distance_and_tie_breaks(
    session_factory: SessionFactory,
) -> None:
    graph = await _create_graph(session_factory, contents=["near", "mid", "far", "tie"])
    await _embed_graph(
        session_factory,
        graph,
        vectors=[
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
    )
    async with session_factory() as session:
        repo = ChunkEmbeddingRepository(session)
        matches = await repo.search_similar(
            spec=SPEC,
            query_embedding=[1.0, 0.0, 0.0],
        )

    assert [match.chunk_id for match in matches] == [
        graph.chunks[2].id,
        graph.chunks[3].id,
        graph.chunks[1].id,
        graph.chunks[0].id,
    ]
    assert matches[0].similarity == pytest.approx(1.0)
    assert matches[0].distance == pytest.approx(0.0)
    assert matches[1].similarity == pytest.approx(1.0)
    assert matches[2].distance == pytest.approx(1.0)
    assert matches[2].similarity == pytest.approx(0.0)
    assert matches[3].distance == pytest.approx(2.0)
    assert matches[3].similarity == pytest.approx(-1.0)
    assert matches[0].chunk_set_id == graph.chunk_set.id
    assert matches[0].content_extraction_id == graph.extraction.id
    assert matches[0].knowledge_item_id == graph.item.id
    assert matches[0].chunk_index == 2
    assert matches[0].chunk_embedding_set_id is not None
    assert matches[0].chunk_embedding_id is not None


async def test_search_similar_filters_by_spec_completion_hash_and_ids(
    session_factory: SessionFactory,
) -> None:
    graph = await _create_graph(session_factory, contents=["match"])
    await _embed_graph(session_factory, graph)

    other_spec = EmbeddingSpec(provider="test", model="model-a", dimensions=4)
    other_graph = await _create_graph(session_factory, contents=["other"])
    await _embed_graph(
        session_factory,
        other_graph,
        spec=other_spec,
        vectors=[[1.0, 0.0, 0.0, 0.0]],
    )
    provider_graph = await _create_graph(session_factory, contents=["provider"])
    await _embed_graph(
        session_factory,
        provider_graph,
        spec=EmbeddingSpec(provider="other", model="model-a", dimensions=3),
    )
    model_graph = await _create_graph(session_factory, contents=["model"])
    await _embed_graph(
        session_factory,
        model_graph,
        spec=EmbeddingSpec(provider="test", model="model-b", dimensions=3),
    )
    incomplete_graph = await _create_graph(session_factory, contents=["incomplete"])
    await _embed_graph(session_factory, incomplete_graph, completed=False)
    stale_graph = await _create_graph(session_factory, contents=["stale"])
    await _embed_graph(
        session_factory,
        stale_graph,
        stale_chunks={stale_graph.chunks[0].id},
    )
    second_user_graph = await _create_graph(session_factory, contents=["second-user"])
    await _embed_graph(session_factory, second_user_graph)

    async with session_factory() as session:
        repo = ChunkEmbeddingRepository(session)
        all_matches = await repo.search_similar(
            spec=SPEC,
            query_embedding=[1.0, 0.0, 0.0],
        )
        assert {match.chunk_id for match in all_matches} == {
            graph.chunks[0].id,
            second_user_graph.chunks[0].id,
        }

        by_item = await repo.search_similar(
            spec=SPEC,
            query_embedding=[1.0, 0.0, 0.0],
            knowledge_item_id=graph.item.id,
        )
        assert [match.chunk_id for match in by_item] == [graph.chunks[0].id]

        by_set = await repo.search_similar(
            spec=SPEC,
            query_embedding=[1.0, 0.0, 0.0],
            chunk_set_id=second_user_graph.chunk_set.id,
        )
        assert [match.chunk_id for match in by_set] == [second_user_graph.chunks[0].id]

        by_user = await repo.search_similar(
            spec=SPEC,
            query_embedding=[1.0, 0.0, 0.0],
            user_id=graph.user.id,
        )
        assert [match.chunk_id for match in by_user] == [graph.chunks[0].id]

        limited = await repo.search_similar(
            spec=SPEC,
            query_embedding=[1.0, 0.0, 0.0],
            limit=1,
        )
        assert len(limited) == 1

        empty = await repo.search_similar(
            spec=SPEC,
            query_embedding=[1.0, 0.0, 0.0],
            knowledge_item_id=uuid.uuid4(),
        )
        assert empty == []


async def test_search_similar_active_only_filters_old_chunk_set_versions(
    session_factory: SessionFactory,
) -> None:
    graph_v1 = await _create_graph(session_factory, contents=["old"])
    async with session_factory() as session:
        extraction = await session.get(ContentExtraction, graph_v1.extraction.id)
        assert extraction is not None
        old_set = await session.get(ContentChunkSet, graph_v1.chunk_set.id)
        assert old_set is not None
        old_set.strategy_version = 1
        await session.flush()
        new_set = ContentChunkSet(
            content_extraction_id=extraction.id,
            knowledge_item_id=graph_v1.item.id,
            strategy_name="recursive",
            strategy_version=2,
            tokenizer_name="whitespace",
            tokenizer_version=1,
            target_tokens=400,
            max_tokens=600,
            overlap_tokens=50,
            config_hash="2" * 64,
            chunk_count=1,
            total_tokens=1,
            source_content_hash=extraction.content_hash or _hash(""),
            source_title=None,
            source_metadata={},
        )
        session.add(new_set)
        await session.flush()
        new_chunk = ContentChunk(
            chunk_set_id=new_set.id,
            chunk_index=0,
            content="new",
            content_hash=_hash("new"),
            token_count=1,
            start_char=0,
            end_char=3,
            heading_path=[],
            chunk_metadata={},
        )
        session.add(new_chunk)
        await session.commit()
        await session.refresh(new_set)
        await session.refresh(new_chunk)
    graph_v2 = Graph(
        user=graph_v1.user,
        item=graph_v1.item,
        extraction=graph_v1.extraction,
        chunk_set=new_set,
        chunks=[new_chunk],
    )
    await _embed_graph(session_factory, graph_v1)
    await _embed_graph(session_factory, graph_v2)

    async with session_factory() as session:
        repo = ChunkEmbeddingRepository(session)
        active = await repo.search_similar(
            spec=SPEC,
            query_embedding=[1.0, 0.0, 0.0],
            active_only=True,
        )
        all_versions = await repo.search_similar(
            spec=SPEC,
            query_embedding=[1.0, 0.0, 0.0],
            active_only=False,
        )

    assert {match.chunk_set_id for match in active} == {graph_v2.chunk_set.id}
    assert {match.chunk_set_id for match in all_versions} == {
        graph_v1.chunk_set.id,
        graph_v2.chunk_set.id,
    }


async def test_search_similar_validates_query_and_limit(
    session_factory: SessionFactory,
) -> None:
    async with session_factory() as session:
        repo = ChunkEmbeddingRepository(session)
        for bad_query in ([1.0], [1.0, 2.0, 3.0, 4.0], [float("nan"), 1.0]):
            with pytest.raises(ValueError):
                await repo.search_similar(spec=SPEC, query_embedding=bad_query)
        for bad_limit in (0, -1, True):
            with pytest.raises(ValueError):
                await repo.search_similar(
                    spec=SPEC,
                    query_embedding=[1.0, 0.0, 0.0],
                    limit=bad_limit,
                )


async def test_search_similar_validates_spec_dimensions_consistent_with_query() -> None:
    assert validate_query_vector([1.0, 0.0, 0.0], SPEC.dimensions) == [1.0, 0.0, 0.0]


async def test_embedding_indexes_have_no_ann_indexes(session_factory: SessionFactory) -> None:
    async with session_factory() as session:
        rows = (
            await session.execute(
                text(
                    "SELECT indexname, indexdef FROM pg_indexes "
                    "WHERE tablename IN ('chunk_embeddings', 'chunk_embedding_sets')"
                )
            )
        ).all()
    indexes = {row[0]: row[1] for row in rows}
    assert "ix_chunk_embeddings_chunk_id" in indexes
    assert "ix_chunk_embedding_sets_spec_completed" in indexes
    partial = indexes["ix_chunk_embedding_sets_spec_completed"]
    assert "WHERE" in partial.upper()
    assert "completed_at" in partial
    for definition in indexes.values():
        lowered = definition.lower()
        assert "hnsw" not in lowered
        assert "ivfflat" not in lowered


async def test_embedding_fk_cascades_and_vector_type(session_factory: SessionFactory) -> None:
    graph = await _create_graph(session_factory, contents=["hello"])
    embedding_set = await _embed_graph(session_factory, graph)
    async with session_factory() as session:
        row = await session.scalar(
            select(ChunkEmbedding).where(ChunkEmbedding.embedding_set_id == embedding_set.id)
        )
        assert row is not None
        assert isinstance(ChunkEmbedding.__table__.c.embedding.type, VECTOR)
        await session.delete(graph.chunk_set)
        await session.commit()
        remaining_sets = await session.scalar(
            select(func.count())
            .select_from(ChunkEmbeddingSet)
            .where(ChunkEmbeddingSet.id == embedding_set.id)
        )
        remaining_embeddings = await session.scalar(
            select(func.count()).select_from(ChunkEmbedding)
        )
    assert remaining_sets == 0
    assert remaining_embeddings == 0


async def test_upsert_many_repairs_dimension_only_drift(
    session_factory: SessionFactory,
) -> None:
    graph = await _create_graph(session_factory, contents=["hello"])
    chunk = graph.chunks[0]
    async with session_factory() as session:
        embedding_set = await ChunkEmbeddingSetRepository(session).create_if_absent(
            chunk_set_id=graph.chunk_set.id,
            provider=SPEC.provider,
            model=SPEC.canonical_model,
            dimensions=SPEC.dimensions,
            spec_hash=SPEC.spec_hash,
        )
        assert embedding_set is not None
        session.add(
            ChunkEmbedding(
                embedding_set_id=embedding_set.id,
                chunk_id=chunk.id,
                dimensions=2,
                embedding=[1.0, 0.0],
                chunk_content_hash=chunk.content_hash,
            )
        )
        await session.commit()

    async with session_factory() as session:
        await ChunkEmbeddingRepository(session).upsert_many(
            [
                {
                    "embedding_set_id": embedding_set.id,
                    "chunk_id": chunk.id,
                    "dimensions": 3,
                    "embedding": [0.25, 0.5, 0.75],
                    "chunk_content_hash": chunk.content_hash,
                }
            ]
        )
        await session.commit()

    async with session_factory() as session:
        rows = await ChunkEmbeddingRepository(session).list_for_set(embedding_set.id)
    assert len(rows) == 1
    assert rows[0].dimensions == 3
    assert len(rows[0].embedding) == 3
    assert rows[0].embedding == pytest.approx([0.25, 0.5, 0.75])
    assert rows[0].chunk_content_hash == chunk.content_hash
