import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.content import normalize
from memory_vault.content.extraction import (
    ContentExtractor,
    EmptyExtractionResult,
    ExtractionError,
    ExtractionStatus,
    RetryableExtractionError,
    TerminalExtractionError,
    TextExtractor,
    TextInput,
    WebPageInput,
)
from memory_vault.content.extraction.web import WebPageExtractor
from memory_vault.models.knowledge_item import KnowledgeSourceType
from memory_vault.repositories.content_extractions import ContentExtractionRepository
from memory_vault.repositories.knowledge_items import KnowledgeItemRepository
from memory_vault.services.outbox import PermanentOutboxError

EXTRACTION_REQUESTED_EVENT_TYPE = "extraction.requested"
KNOWLEDGE_ITEM_AGGREGATE_TYPE = "knowledge_item"
UNSUPPORTED_SOURCE_TYPE_CODE = "UNSUPPORTED_SOURCE_TYPE"


class ContentExtractionOutcome(StrEnum):
    PERSISTED = "PERSISTED"
    ALREADY_EXISTS = "ALREADY_EXISTS"
    ITEM_MISSING = "ITEM_MISSING"


@dataclass(frozen=True, slots=True)
class ContentExtractionResult:
    outcome: ContentExtractionOutcome
    status: ExtractionStatus | None = None


@dataclass(frozen=True, slots=True)
class _ExtractionSource:
    knowledge_item_id: uuid.UUID
    source_type: KnowledgeSourceType
    content: str
    title: str | None


_EXTRACTORS: dict[KnowledgeSourceType, ContentExtractor[Any]] = {
    KnowledgeSourceType.TELEGRAM_MESSAGE: TextExtractor(),
    KnowledgeSourceType.URL: WebPageExtractor(),
}

_INPUT_BUILDERS: dict[
    KnowledgeSourceType,
    Callable[[_ExtractionSource], TextInput | WebPageInput],
] = {
    KnowledgeSourceType.TELEGRAM_MESSAGE: lambda source: TextInput(
        text=source.content, title=source.title
    ),
    KnowledgeSourceType.URL: lambda source: WebPageInput(url=source.content),
}


class ContentExtractionService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.knowledge_items = KnowledgeItemRepository(session)
        self.extractions = ContentExtractionRepository(session)

    async def extract_for_item(self, knowledge_item_id: uuid.UUID) -> ContentExtractionResult:
        """Extract and persist content for a knowledge item.

        The work spans three phases: a short read transaction, extraction
        outside any transaction, then a short write transaction. The ORM item
        is copied into a plain object inside the read transaction so no ORM
        instance is used after that block ends.
        """
        async with self.session.begin():
            item = await self.knowledge_items.get_by_id(knowledge_item_id)

            if item is None:
                return ContentExtractionResult(ContentExtractionOutcome.ITEM_MISSING)

            source = _ExtractionSource(
                knowledge_item_id=item.id,
                source_type=item.source_type,
                content=item.content,
                title=item.title,
            )
            extractor = _EXTRACTORS.get(source.source_type)
            input_builder = _INPUT_BUILDERS.get(source.source_type)

            if extractor is not None and input_builder is not None:
                existing = await self.extractions.get_terminal(
                    knowledge_item_id=source.knowledge_item_id,
                    extractor_type=extractor.extractor_type,
                    extractor_version=extractor.version,
                )
                if existing is not None:
                    return ContentExtractionResult(
                        ContentExtractionOutcome.ALREADY_EXISTS,
                        existing.status,
                    )

        if extractor is None or input_builder is None:
            error = TerminalExtractionError(
                UNSUPPORTED_SOURCE_TYPE_CODE,
                f"no extractor is wired for source type {source.source_type.value}",
            )
            await self._persist_failure(source, extractor, error)
            raise PermanentOutboxError(str(error), code=error.code) from error

        source_input = input_builder(source)

        try:
            result = await extractor.extract(source_input)
        except asyncio.CancelledError:
            raise
        except TerminalExtractionError as exc:
            await self._persist_failure(source, extractor, exc)
            raise PermanentOutboxError(str(exc), code=exc.code) from exc
        except RetryableExtractionError as exc:
            await self._persist_failure(source, extractor, exc)
            raise
        except ExtractionError as exc:
            await self._persist_failure(source, extractor, exc)
            raise

        async with self.session.begin():
            if isinstance(result, EmptyExtractionResult):
                row = await self.extractions.create_terminal_if_absent(
                    knowledge_item_id=source.knowledge_item_id,
                    extractor_type=extractor.extractor_type,
                    extractor_version=extractor.version,
                    status=ExtractionStatus.EMPTY,
                    title=None,
                    content=None,
                    content_hash=None,
                    extraction_metadata=result.metadata,
                    empty_reason=result.reason,
                )
            else:
                normalized = normalize(result.content)
                row = await self.extractions.create_terminal_if_absent(
                    knowledge_item_id=source.knowledge_item_id,
                    extractor_type=extractor.extractor_type,
                    extractor_version=extractor.version,
                    status=ExtractionStatus.SUCCESS,
                    title=result.title,
                    content=normalized.content,
                    content_hash=normalized.content_hash,
                    extraction_metadata=result.metadata,
                    empty_reason=None,
                )

            if row is not None:
                return ContentExtractionResult(
                    ContentExtractionOutcome.PERSISTED,
                    row.status,
                )

            existing = await self.extractions.get_terminal(
                knowledge_item_id=source.knowledge_item_id,
                extractor_type=extractor.extractor_type,
                extractor_version=extractor.version,
            )
            if existing is not None:
                return ContentExtractionResult(
                    ContentExtractionOutcome.ALREADY_EXISTS,
                    existing.status,
                )

            raise RuntimeError(
                "terminal extraction insert lost its race but no terminal row is visible"
            )

    async def _persist_failure(
        self,
        source: _ExtractionSource,
        extractor: ContentExtractor[Any] | None,
        error: ExtractionError,
    ) -> None:
        async with self.session.begin():
            await self.extractions.create_failed(
                knowledge_item_id=source.knowledge_item_id,
                extractor_type=extractor.extractor_type if extractor is not None else None,
                extractor_version=extractor.version if extractor is not None else None,
                error_code=error.code,
                error_message=error.message,
            )
