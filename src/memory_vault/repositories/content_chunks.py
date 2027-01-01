import uuid
from collections.abc import Mapping, Sequence
from typing import Any, cast

from sqlalchemy import Table, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.models.content_chunk import ContentChunk
from memory_vault.models.content_chunk_set import ContentChunkSet


class ContentChunkSetRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_id(self, chunk_set_id: uuid.UUID) -> ContentChunkSet | None:
        return await self.session.get(ContentChunkSet, chunk_set_id)

    async def get_by_identity(
        self,
        content_extraction_id: uuid.UUID,
        config_hash: str,
    ) -> ContentChunkSet | None:
        stmt = select(ContentChunkSet).where(
            ContentChunkSet.content_extraction_id == content_extraction_id,
            ContentChunkSet.config_hash == config_hash,
        )
        return await self.session.scalar(stmt)

    async def get_active_for_extraction(
        self,
        content_extraction_id: uuid.UUID,
    ) -> ContentChunkSet | None:
        stmt = (
            select(ContentChunkSet)
            .where(ContentChunkSet.content_extraction_id == content_extraction_id)
            .order_by(
                ContentChunkSet.strategy_version.desc(),
                ContentChunkSet.created_at.desc(),
                ContentChunkSet.id.desc(),
            )
            .limit(1)
        )
        return await self.session.scalar(stmt)

    async def list_by_extraction(
        self,
        content_extraction_id: uuid.UUID,
    ) -> list[ContentChunkSet]:
        stmt = (
            select(ContentChunkSet)
            .where(ContentChunkSet.content_extraction_id == content_extraction_id)
            .order_by(ContentChunkSet.created_at, ContentChunkSet.id)
        )
        result = await self.session.scalars(stmt)
        return list(result.all())

    async def create_if_absent(
        self,
        *,
        content_extraction_id: uuid.UUID,
        knowledge_item_id: uuid.UUID,
        strategy_name: str,
        strategy_version: int,
        tokenizer_name: str,
        tokenizer_version: int,
        target_tokens: int,
        max_tokens: int,
        overlap_tokens: int,
        config_hash: str,
        chunk_count: int,
        total_tokens: int,
        source_content_hash: str,
        source_title: str | None,
        source_metadata: dict[str, Any],
    ) -> ContentChunkSet | None:
        stmt = (
            pg_insert(ContentChunkSet)
            .values(
                id=uuid.uuid4(),
                content_extraction_id=content_extraction_id,
                knowledge_item_id=knowledge_item_id,
                strategy_name=strategy_name,
                strategy_version=strategy_version,
                tokenizer_name=tokenizer_name,
                tokenizer_version=tokenizer_version,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                config_hash=config_hash,
                chunk_count=chunk_count,
                total_tokens=total_tokens,
                source_content_hash=source_content_hash,
                source_title=source_title,
                source_metadata=source_metadata,
            )
            .on_conflict_do_nothing(
                index_elements=[
                    ContentChunkSet.content_extraction_id,
                    ContentChunkSet.config_hash,
                ],
            )
            .returning(ContentChunkSet)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()


class ContentChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert_many(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows:
            return 0
        normalized: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            data.setdefault("id", uuid.uuid4())
            if "chunk_metadata" in data and "metadata" not in data:
                data["metadata"] = data.pop("chunk_metadata")
            normalized.append(data)
        await self.session.execute(
            cast(Table, ContentChunk.__table__).insert(),
            normalized,
        )
        return len(normalized)

    async def count_for_set(self, chunk_set_id: uuid.UUID) -> int:
        total = await self.session.scalar(
            select(func.count())
            .select_from(ContentChunk)
            .where(ContentChunk.chunk_set_id == chunk_set_id)
        )
        return int(total or 0)

    async def list_for_set(self, chunk_set_id: uuid.UUID) -> list[ContentChunk]:
        stmt = (
            select(ContentChunk)
            .where(ContentChunk.chunk_set_id == chunk_set_id)
            .order_by(ContentChunk.chunk_index)
        )
        result = await self.session.scalars(stmt)
        return list(result.all())
