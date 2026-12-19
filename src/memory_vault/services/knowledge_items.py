import uuid
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.content import normalize
from memory_vault.content.urls import parse_url_only, url_source_id
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.repositories.knowledge_items import KnowledgeItemRepository
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.repositories.saved_messages import SavedMessageRepository
from memory_vault.services.content_extraction import (
    EXTRACTION_REQUESTED_EVENT_TYPE,
    KNOWLEDGE_ITEM_AGGREGATE_TYPE,
)


class KnowledgeItemOutcome(StrEnum):
    CREATED = "CREATED"
    ALREADY_EXISTS = "ALREADY_EXISTS"
    MESSAGE_MISSING = "MESSAGE_MISSING"
    EMPTY_CONTENT = "EMPTY_CONTENT"


@dataclass(frozen=True, slots=True)
class KnowledgeItemCreationResult:
    outcome: KnowledgeItemOutcome
    item: KnowledgeItem | None = None


@dataclass(frozen=True, slots=True)
class KnowledgeSourceInput:
    user_id: uuid.UUID
    source_type: KnowledgeSourceType
    source_id: uuid.UUID
    text: str
    title: str | None = None


class KnowledgeItemService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.messages = SavedMessageRepository(session)
        self.knowledge_items = KnowledgeItemRepository(session)
        self.outbox = OutboxRepository(session)

    async def create_from_source(self, source: KnowledgeSourceInput) -> KnowledgeItemCreationResult:
        """Normalize source text and create its knowledge item if absent.

        This service owns the unit of work: one ``session.begin()`` transaction
        contains the existence check and the insert. Callers must pass a session
        that is not already inside an explicit transaction and must use
        ``expire_on_commit=False`` if they read the returned item after the
        session closes.
        """
        async with self.session.begin():
            return await self._create(
                source,
                enqueue_extraction=source.source_type is KnowledgeSourceType.TELEGRAM_MESSAGE,
            )

    async def _create(
        self,
        source: KnowledgeSourceInput,
        *,
        enqueue_extraction: bool,
    ) -> KnowledgeItemCreationResult:
        existing = await self.knowledge_items.get_by_source(
            user_id=source.user_id,
            source_type=source.source_type,
            source_id=source.source_id,
        )

        if existing is not None:
            return KnowledgeItemCreationResult(
                KnowledgeItemOutcome.ALREADY_EXISTS,
                item=existing,
            )

        normalized = normalize(source.text)

        if normalized.content == "":
            return KnowledgeItemCreationResult(KnowledgeItemOutcome.EMPTY_CONTENT)

        item = await self.knowledge_items.create_if_absent(
            user_id=source.user_id,
            source_type=source.source_type,
            source_id=source.source_id,
            content=normalized.content,
            content_hash=normalized.content_hash,
            title=source.title,
        )

        if item is not None:
            if enqueue_extraction:
                await self.outbox.create(
                    event_type=EXTRACTION_REQUESTED_EVENT_TYPE,
                    aggregate_type=KNOWLEDGE_ITEM_AGGREGATE_TYPE,
                    aggregate_id=item.id,
                    payload={"knowledge_item_id": str(item.id)},
                )

            return KnowledgeItemCreationResult(
                KnowledgeItemOutcome.CREATED,
                item=item,
            )

        existing = await self.knowledge_items.get_by_source(
            user_id=source.user_id,
            source_type=source.source_type,
            source_id=source.source_id,
        )

        return KnowledgeItemCreationResult(
            KnowledgeItemOutcome.ALREADY_EXISTS,
            item=existing,
        )

    async def create_from_saved_message(self, message_id: uuid.UUID) -> KnowledgeItemCreationResult:
        """Normalize a saved message and create its knowledge item if absent.

        This service owns the unit of work: one ``session.begin()`` transaction
        contains the message load, the existence check and the insert. Callers
        must pass a session that is not already inside an explicit transaction
        and must use ``expire_on_commit=False`` if they read the returned item
        after the session closes.
        """
        async with self.session.begin():
            message = await self.messages.get_by_id(message_id)

            if message is None:
                return KnowledgeItemCreationResult(KnowledgeItemOutcome.MESSAGE_MISSING)

            canonical_url = parse_url_only(message.text)

            if canonical_url is not None:
                return await self._create(
                    KnowledgeSourceInput(
                        user_id=message.user_id,
                        source_type=KnowledgeSourceType.URL,
                        source_id=url_source_id(message.user_id, canonical_url),
                        text=canonical_url,
                        title=None,
                    ),
                    enqueue_extraction=True,
                )

            return await self._create(
                KnowledgeSourceInput(
                    user_id=message.user_id,
                    source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                    source_id=message.id,
                    text=message.text,
                ),
                enqueue_extraction=True,
            )
