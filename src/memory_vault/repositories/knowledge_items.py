import uuid

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType


class KnowledgeItemRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_source(
        self,
        *,
        source_type: KnowledgeSourceType,
        source_id: uuid.UUID,
    ) -> KnowledgeItem | None:
        """Return the knowledge item for this source, or ``None`` when absent."""
        stmt = select(KnowledgeItem).where(
            KnowledgeItem.source_type == source_type,
            KnowledgeItem.source_id == source_id,
        )
        return await self.session.scalar(stmt)

    async def create_if_absent(
        self,
        *,
        user_id: uuid.UUID,
        source_type: KnowledgeSourceType,
        source_id: uuid.UUID,
        content: str,
        content_hash: str,
    ) -> KnowledgeItem | None:
        """Insert the item unless a row already exists for this source.

        The existence check and the insert are fused into one statement:
        ``ON CONFLICT`` on the ``(source_type, source_id)`` unique index makes
        the check atomic, so concurrent producers of the same source cannot
        both insert a row. ``title`` and ``status`` are left at their model
        defaults. Returns ``None`` when the row already exists; otherwise
        returns the inserted item.
        """
        stmt = (
            insert(KnowledgeItem)
            .values(
                user_id=user_id,
                source_type=source_type,
                source_id=source_id,
                content=content,
                content_hash=content_hash,
            )
            .on_conflict_do_nothing(
                index_elements=[KnowledgeItem.source_type, KnowledgeItem.source_id],
            )
            .returning(KnowledgeItem)
        )

        result = await self.session.execute(stmt)

        return result.scalar_one_or_none()
