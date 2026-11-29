import uuid
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.content import normalize
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.repositories.knowledge_items import KnowledgeItemRepository
from memory_vault.repositories.saved_messages import SavedMessageRepository


class KnowledgeItemOutcome(StrEnum):
    CREATED = "CREATED"
    ALREADY_EXISTS = "ALREADY_EXISTS"
    MESSAGE_MISSING = "MESSAGE_MISSING"
    EMPTY_CONTENT = "EMPTY_CONTENT"


@dataclass(frozen=True, slots=True)
class KnowledgeItemCreationResult:
    outcome: KnowledgeItemOutcome
    item: KnowledgeItem | None = None


class KnowledgeItemService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.messages = SavedMessageRepository(session)
        self.knowledge_items = KnowledgeItemRepository(session)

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

            existing = await self.knowledge_items.get_by_source(
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
            )

            if existing is not None:
                return KnowledgeItemCreationResult(
                    KnowledgeItemOutcome.ALREADY_EXISTS,
                    item=existing,
                )

            normalized = normalize(message.text)

            if normalized.content == "":
                return KnowledgeItemCreationResult(KnowledgeItemOutcome.EMPTY_CONTENT)

            item = await self.knowledge_items.create_if_absent(
                user_id=message.user_id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
                content=normalized.content,
                content_hash=normalized.content_hash,
            )

            if item is not None:
                return KnowledgeItemCreationResult(
                    KnowledgeItemOutcome.CREATED,
                    item=item,
                )

            existing = await self.knowledge_items.get_by_source(
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
            )

            return KnowledgeItemCreationResult(
                KnowledgeItemOutcome.ALREADY_EXISTS,
                item=existing,
            )
