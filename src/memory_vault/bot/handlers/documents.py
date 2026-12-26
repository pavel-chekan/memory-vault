import logging

from aiogram import F, Router
from aiogram.types import Document, Message, Update
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.schemas.source_files import TelegramDocumentCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.source_files import SourceFileService

logger = logging.getLogger(__name__)

router = Router(name="documents")


def _validation_summary(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        kind = str(error.get("type", "validation_error"))
        parts.append(f"{location}:{kind}" if location else kind)
    return ", ".join(parts) or "validation error"


def _looks_like_pdf(document: Document) -> bool:
    if document.mime_type:
        return document.mime_type.lower() == "application/pdf"

    filename = document.file_name
    return filename is not None and filename.lower().endswith(".pdf")


@router.message(F.document)
async def handle_document(
    message: Message,
    event_update: Update,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Adapt an incoming Telegram document into ``SourceFileService``.

    This handler only records metadata and enqueues ``source_file.received``;
    it performs no download, hashing or object-storage work. Missing sender or
    file identifiers and documents that do not look like a PDF are ignored.
    """
    sender = message.from_user
    document = message.document

    if sender is None or document is None:
        logger.debug("Ignoring document message %s without sender or document", message.message_id)
        return

    if not document.file_id or not document.file_unique_id:
        logger.debug(
            "Ignoring document message %s with missing file identifiers",
            message.message_id,
        )
        return

    if not _looks_like_pdf(document):
        logger.debug(
            "Ignoring non-PDF document message %s (mime_type=%r, file_name=%r)",
            message.message_id,
            document.mime_type,
            document.file_name,
        )
        return

    try:
        data = TelegramDocumentCreate(
            telegram_update_id=event_update.update_id,
            telegram_chat_id=message.chat.id,
            telegram_message_id=message.message_id,
            file_id=document.file_id,
            file_unique_id=document.file_unique_id,
            original_filename=document.file_name,
            declared_mime_type=document.mime_type,
            declared_size_bytes=document.file_size,
            user=TelegramUserCreate(
                telegram_user_id=sender.id,
                username=sender.username,
                first_name=sender.first_name,
                last_name=sender.last_name,
                language_code=sender.language_code,
            ),
        )
    except ValidationError as exc:
        logger.warning(
            "Ignoring document message %s with invalid metadata (%s)",
            message.message_id,
            _validation_summary(exc),
        )
        return

    async with session_factory() as session:
        await SourceFileService(session).register_incoming_document(data)
