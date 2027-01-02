import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import bindparam, cast, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from memory_vault.content.embeddings import EmbeddingSpec, validate_query_vector
from memory_vault.models.chunk_embedding import ChunkEmbedding
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk import ContentChunk
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.knowledge_item import KnowledgeItem


@dataclass(frozen=True, slots=True)
class ChunkEmbeddingMatch:
    chunk_embedding_id: uuid.UUID
    chunk_embedding_set_id: uuid.UUID
    chunk_id: uuid.UUID
    chunk_set_id: uuid.UUID
    content_extraction_id: uuid.UUID
    knowledge_item_id: uuid.UUID
    chunk_index: int
    distance: float
    similarity: float


class ChunkEmbeddingSetRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_id(self, embedding_set_id: uuid.UUID) -> ChunkEmbeddingSet | None:
        return await self.session.get(ChunkEmbeddingSet, embedding_set_id)

    async def get_by_identity(
        self,
        chunk_set_id: uuid.UUID,
        spec_hash: str,
    ) -> ChunkEmbeddingSet | None:
        stmt = select(ChunkEmbeddingSet).where(
            ChunkEmbeddingSet.chunk_set_id == chunk_set_id,
            ChunkEmbeddingSet.spec_hash == spec_hash,
        )
        return await self.session.scalar(stmt)

    async def create_if_absent(
        self,
        *,
        chunk_set_id: uuid.UUID,
        provider: str,
        model: str,
        dimensions: int,
        spec_hash: str,
    ) -> ChunkEmbeddingSet | None:
        stmt = (
            pg_insert(ChunkEmbeddingSet)
            .values(
                id=uuid.uuid4(),
                chunk_set_id=chunk_set_id,
                provider=provider,
                model=model,
                dimensions=dimensions,
                spec_hash=spec_hash,
            )
            .on_conflict_do_nothing(
                index_elements=[
                    ChunkEmbeddingSet.chunk_set_id,
                    ChunkEmbeddingSet.spec_hash,
                ],
            )
            .returning(ChunkEmbeddingSet)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_for_update(
        self,
        embedding_set_id: uuid.UUID,
    ) -> ChunkEmbeddingSet | None:
        stmt = (
            select(ChunkEmbeddingSet)
            .where(ChunkEmbeddingSet.id == embedding_set_id)
            .with_for_update()
        )
        return await self.session.scalar(stmt)

    async def mark_completed(
        self,
        embedding_set_id: uuid.UUID,
        completed_at: datetime,
    ) -> ChunkEmbeddingSet | None:
        stmt = (
            update(ChunkEmbeddingSet)
            .where(ChunkEmbeddingSet.id == embedding_set_id)
            .values(completed_at=completed_at)
            .returning(ChunkEmbeddingSet)
            .execution_options(synchronize_session=False, populate_existing=True)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_chunk_set(self, chunk_set_id: uuid.UUID) -> list[ChunkEmbeddingSet]:
        stmt = (
            select(ChunkEmbeddingSet)
            .where(ChunkEmbeddingSet.chunk_set_id == chunk_set_id)
            .order_by(ChunkEmbeddingSet.created_at, ChunkEmbeddingSet.id)
        )
        result = await self.session.scalars(stmt)
        return list(result.all())


class ChunkEmbeddingRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_many(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows:
            return 0
        normalized: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            data.setdefault("id", uuid.uuid4())
            normalized.append(data)
        stmt = pg_insert(ChunkEmbedding).values(normalized)
        stmt = stmt.on_conflict_do_update(
            index_elements=[
                ChunkEmbedding.embedding_set_id,
                ChunkEmbedding.chunk_id,
            ],
            set_={
                "embedding": stmt.excluded.embedding,
                "dimensions": stmt.excluded.dimensions,
                "chunk_content_hash": stmt.excluded.chunk_content_hash,
                "updated_at": func.now(),
            },
            where=or_(
                ChunkEmbedding.chunk_content_hash.is_distinct_from(
                    stmt.excluded.chunk_content_hash
                ),
                ChunkEmbedding.dimensions.is_distinct_from(stmt.excluded.dimensions),
            ),
        )
        await self.session.execute(stmt)
        return len(normalized)

    async def list_for_set(self, embedding_set_id: uuid.UUID) -> list[ChunkEmbedding]:
        stmt = (
            select(ChunkEmbedding)
            .where(ChunkEmbedding.embedding_set_id == embedding_set_id)
            .order_by(ChunkEmbedding.chunk_id)
        )
        result = await self.session.scalars(stmt)
        return list(result.all())

    async def count_covered(
        self,
        *,
        embedding_set_id: uuid.UUID,
        chunk_set_id: uuid.UUID,
        dimensions: int,
    ) -> int:
        stmt = (
            select(func.count())
            .select_from(ChunkEmbedding)
            .join(ContentChunk, ContentChunk.id == ChunkEmbedding.chunk_id)
            .where(
                ChunkEmbedding.embedding_set_id == embedding_set_id,
                ContentChunk.chunk_set_id == chunk_set_id,
                ChunkEmbedding.dimensions == dimensions,
                ChunkEmbedding.chunk_content_hash == ContentChunk.content_hash,
            )
        )
        total = await self.session.scalar(stmt)
        return int(total or 0)

    async def search_similar(
        self,
        *,
        spec: EmbeddingSpec,
        query_embedding: Sequence[float],
        limit: int = 10,
        knowledge_item_id: uuid.UUID | None = None,
        user_id: uuid.UUID | None = None,
        chunk_set_id: uuid.UUID | None = None,
        active_only: bool = True,
    ) -> list[ChunkEmbeddingMatch]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit must be greater than zero")
        query_vector = validate_query_vector(query_embedding, spec.dimensions)

        query_param = cast(
            bindparam("query_embedding", value=query_vector, type_=VECTOR()),
            VECTOR(),
        )
        distance = ChunkEmbedding.embedding.cosine_distance(query_param).label("distance")

        stmt = (
            select(
                ChunkEmbedding.id,
                ChunkEmbedding.embedding_set_id,
                ChunkEmbedding.chunk_id,
                ContentChunkSet.id,
                ContentChunkSet.content_extraction_id,
                ContentChunkSet.knowledge_item_id,
                ContentChunk.chunk_index,
                distance,
            )
            .select_from(ChunkEmbedding)
            .join(
                ChunkEmbeddingSet,
                ChunkEmbeddingSet.id == ChunkEmbedding.embedding_set_id,
            )
            .join(ContentChunk, ContentChunk.id == ChunkEmbedding.chunk_id)
            .join(ContentChunkSet, ContentChunkSet.id == ContentChunk.chunk_set_id)
            .where(
                ChunkEmbeddingSet.spec_hash == spec.spec_hash,
                ChunkEmbeddingSet.provider == spec.provider,
                ChunkEmbeddingSet.model == spec.canonical_model,
                ChunkEmbeddingSet.dimensions == spec.dimensions,
                ChunkEmbeddingSet.completed_at.is_not(None),
                ChunkEmbedding.dimensions == spec.dimensions,
                ChunkEmbedding.chunk_content_hash == ContentChunk.content_hash,
            )
        )
        if knowledge_item_id is not None:
            stmt = stmt.where(ContentChunkSet.knowledge_item_id == knowledge_item_id)
        if chunk_set_id is not None:
            stmt = stmt.where(ContentChunkSet.id == chunk_set_id)
        if user_id is not None:
            stmt = stmt.join(
                KnowledgeItem,
                KnowledgeItem.id == ContentChunkSet.knowledge_item_id,
            ).where(KnowledgeItem.user_id == user_id)
        if active_only:
            active = aliased(ContentChunkSet)
            active_chunk_set_id = (
                select(active.id)
                .where(active.content_extraction_id == ContentChunkSet.content_extraction_id)
                .order_by(
                    active.strategy_version.desc(),
                    active.created_at.desc(),
                    active.id.desc(),
                )
                .limit(1)
                .correlate(ContentChunkSet)
                .scalar_subquery()
            )
            stmt = stmt.where(ContentChunkSet.id == active_chunk_set_id)

        stmt = stmt.order_by(
            distance.asc(),
            ContentChunkSet.id.asc(),
            ContentChunk.chunk_index.asc(),
            ContentChunk.id.asc(),
        ).limit(limit)

        rows = (await self.session.execute(stmt)).all()
        matches: list[ChunkEmbeddingMatch] = []
        for row in rows:
            row_distance = float(row[7])
            matches.append(
                ChunkEmbeddingMatch(
                    chunk_embedding_id=row[0],
                    chunk_embedding_set_id=row[1],
                    chunk_id=row[2],
                    chunk_set_id=row[3],
                    content_extraction_id=row[4],
                    knowledge_item_id=row[5],
                    chunk_index=row[6],
                    distance=row_distance,
                    similarity=1.0 - row_distance,
                )
            )
        return matches
