import uuid
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.content_extraction import ContentExtraction

_TERMINAL_STATUSES = (ExtractionStatus.SUCCESS, ExtractionStatus.EMPTY)
_TERMINAL_INDEX_WHERE = text("status IN ('SUCCESS', 'EMPTY')")


class ContentExtractionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_id(self, extraction_id: uuid.UUID) -> ContentExtraction | None:
        return await self.session.get(ContentExtraction, extraction_id)

    async def get_for_update(self, extraction_id: uuid.UUID) -> ContentExtraction | None:
        stmt = (
            select(ContentExtraction).where(ContentExtraction.id == extraction_id).with_for_update()
        )
        return await self.session.scalar(stmt)

    async def get_terminal(
        self,
        *,
        knowledge_item_id: uuid.UUID,
        extractor_type: ExtractorType,
        extractor_version: int,
    ) -> ContentExtraction | None:
        """Return the terminal extraction for this item and extractor, if any.

        The partial unique index guarantees at most one ``SUCCESS``/``EMPTY``
        row per ``(knowledge_item_id, extractor_type, extractor_version)``, so
        at most one row can match.
        """
        stmt = select(ContentExtraction).where(
            ContentExtraction.knowledge_item_id == knowledge_item_id,
            ContentExtraction.extractor_type == extractor_type,
            ContentExtraction.extractor_version == extractor_version,
            ContentExtraction.status.in_(_TERMINAL_STATUSES),
        )

        return await self.session.scalar(stmt)

    async def create_terminal_if_absent(
        self,
        *,
        knowledge_item_id: uuid.UUID,
        extractor_type: ExtractorType,
        extractor_version: int,
        status: ExtractionStatus,
        title: str | None,
        content: str | None,
        content_hash: str | None,
        extraction_metadata: dict[str, Any],
        empty_reason: str | None,
    ) -> ContentExtraction | None:
        """Insert a ``SUCCESS``/``EMPTY`` extraction unless one already exists.

        The existence check and the insert are fused into one statement:
        ``ON CONFLICT`` targets the partial unique index over terminal rows, so
        concurrent writers cannot both insert. Returns ``None`` when a terminal
        row already exists; otherwise returns the inserted extraction.
        """
        if status is not ExtractionStatus.SUCCESS and status is not ExtractionStatus.EMPTY:
            raise ValueError(f"status must be SUCCESS or EMPTY, got {status!r}")

        stmt = (
            insert(ContentExtraction)
            .values(
                id=uuid.uuid4(),
                knowledge_item_id=knowledge_item_id,
                extractor_type=extractor_type,
                extractor_version=extractor_version,
                status=status,
                title=title,
                content=content,
                content_hash=content_hash,
                # Core inserts resolve column keys, and the JSONB column key is
                # the literal "metadata" (not the ORM attribute name).
                metadata=extraction_metadata,
                error_code=None,
                error_message=None,
                empty_reason=empty_reason,
            )
            .on_conflict_do_nothing(
                index_elements=[
                    ContentExtraction.knowledge_item_id,
                    ContentExtraction.extractor_type,
                    ContentExtraction.extractor_version,
                ],
                index_where=_TERMINAL_INDEX_WHERE,
            )
            .returning(ContentExtraction)
        )

        result = await self.session.execute(stmt)

        return result.scalar_one_or_none()

    async def create_failed(
        self,
        *,
        knowledge_item_id: uuid.UUID,
        extractor_type: ExtractorType | None,
        extractor_version: int | None,
        error_code: str,
        error_message: str | None,
    ) -> ContentExtraction:
        """Insert a ``FAILED`` attempt row.

        ``FAILED`` rows are excluded from the partial unique index, so repeated
        calls accumulate history rather than conflicting.
        """
        stmt = (
            insert(ContentExtraction)
            .values(
                id=uuid.uuid4(),
                knowledge_item_id=knowledge_item_id,
                extractor_type=extractor_type,
                extractor_version=extractor_version,
                status=ExtractionStatus.FAILED,
                title=None,
                content=None,
                content_hash=None,
                metadata={},
                error_code=error_code,
                error_message=error_message,
                empty_reason=None,
            )
            .returning(ContentExtraction)
        )

        result = await self.session.execute(stmt)

        return result.scalar_one()
