import unicodedata
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.content import normalize
from memory_vault.models.knowledge_item import KnowledgeSourceType
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.repositories.knowledge_items import KnowledgeItemRepository
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.repositories.source_files import SourceFileRepository
from memory_vault.repositories.users import UserRepository
from memory_vault.schemas.source_files import TelegramDocumentCreate
from memory_vault.services.content_extraction import (
    EXTRACTION_REQUESTED_EVENT_TYPE,
    KNOWLEDGE_ITEM_AGGREGATE_TYPE,
)
from memory_vault.storage.keys import make_source_file_key

SOURCE_FILE_RECEIVED_EVENT_TYPE = "source_file.received"
SOURCE_FILE_AGGREGATE_TYPE = "source_file"

TITLE_MAX_LENGTH = 255


def clean_filename_title(filename: str | None) -> str | None:
    """Return a display title derived from a filename, or ``None``.

    Control characters are removed, surrounding whitespace is trimmed, the
    result is truncated to the ``KnowledgeItem.title`` column width, and an
    empty result becomes ``None``.
    """
    if filename is None:
        return None

    cleaned = "".join(
        character for character in filename if unicodedata.category(character) != "Cc"
    )
    cleaned = cleaned.strip()

    if not cleaned:
        return None

    cleaned = cleaned[:TITLE_MAX_LENGTH].strip()

    return cleaned or None


class SourceFileService:
    """Persist incoming documents and finalize stored source files.

    ``register_incoming_document`` owns the unit of work: the sender upsert,
    the source-file insert and the ``source_file.received`` outbox event commit
    atomically. It performs no network, storage, hashing or filesystem work.
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.users = UserRepository(session)
        self.source_files = SourceFileRepository(session)
        self.knowledge_items = KnowledgeItemRepository(session)
        self.outbox = OutboxRepository(session)

    async def register_incoming_document(
        self,
        data: TelegramDocumentCreate,
    ) -> SourceFile | None:
        """Store one incoming document and enqueue ``source_file.received``.

        Returns the stored row, or ``None`` when the Telegram update/message
        was already processed (no row and no event is created then).
        """
        async with self.session.begin():
            user = await self.users.upsert(data.user)
            source_file_id = uuid.uuid4()
            storage_key = make_source_file_key(user.id, source_file_id)

            source_file = await self.source_files.create_if_absent(
                source_file_id=source_file_id,
                user_id=user.id,
                telegram_update_id=data.telegram_update_id,
                telegram_chat_id=data.telegram_chat_id,
                telegram_message_id=data.telegram_message_id,
                telegram_file_id=data.file_id,
                telegram_file_unique_id=data.file_unique_id,
                original_filename=data.original_filename,
                declared_mime_type=data.declared_mime_type,
                declared_size_bytes=data.declared_size_bytes,
                storage_key=storage_key,
            )

            if source_file is None:
                return None

            await self.outbox.create(
                event_type=SOURCE_FILE_RECEIVED_EVENT_TYPE,
                aggregate_type=SOURCE_FILE_AGGREGATE_TYPE,
                aggregate_id=source_file.id,
                payload={"source_file_id": str(source_file.id)},
            )

            return source_file

    async def finalize_stored(
        self,
        source_file_id: uuid.UUID,
        *,
        detected_mime_type: str,
        actual_size_bytes: int,
        sha256: str,
    ) -> SourceFile | None:
        """Atomically mark a ``PENDING`` row ``STORED`` and create its item.

        Must be called inside the caller's already-open transaction. The row is
        locked with ``SELECT ... FOR UPDATE``; a missing row or a row that is
        no longer ``PENDING`` is a no-op returning ``None``. The ``PDF``
        knowledge item and its ``extraction.requested`` event are created only
        when the item insert actually inserted a new row, so an existing item
        never produces a duplicate event.
        """
        source_file = await self.source_files.get_for_update(source_file_id)

        if source_file is None or source_file.status is not SourceFileStatus.PENDING:
            return None

        stored = await self.source_files.mark_stored(
            source_file.id,
            detected_mime_type=detected_mime_type,
            actual_size_bytes=actual_size_bytes,
            sha256=sha256,
        )

        if stored is None:
            return None

        content = f"source_file:{source_file.id}"
        item = await self.knowledge_items.create_if_absent(
            user_id=source_file.user_id,
            source_type=KnowledgeSourceType.PDF,
            source_id=source_file.id,
            content=content,
            content_hash=normalize(content).content_hash,
            title=clean_filename_title(source_file.original_filename),
        )

        if item is not None:
            await self.outbox.create(
                event_type=EXTRACTION_REQUESTED_EVENT_TYPE,
                aggregate_type=KNOWLEDGE_ITEM_AGGREGATE_TYPE,
                aggregate_id=item.id,
                payload={"knowledge_item_id": str(item.id)},
            )

        return stored
