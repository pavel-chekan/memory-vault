from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.services.content_chunking import (
    CHUNKING_REQUESTED_EVENT_TYPE,
    CONTENT_CHUNKED_EVENT_TYPE,
)
from memory_vault.services.content_extraction import EXTRACTION_REQUESTED_EVENT_TYPE
from memory_vault.services.saved_messages import MESSAGE_RECEIVED_EVENT_TYPE
from memory_vault.services.source_files import SOURCE_FILE_RECEIVED_EVENT_TYPE
from memory_vault.services.telegram_download import TelegramFileDownloader
from memory_vault.storage.protocol import ObjectStorage
from memory_vault.workers.chunking_requested import (
    create_chunking_requested_handler,
)
from memory_vault.workers.content_chunked import create_content_chunked_handler
from memory_vault.workers.extraction_requested import (
    create_extraction_requested_handler,
)
from memory_vault.workers.message_received import create_message_received_handler
from memory_vault.workers.outbox_worker import OutboxEventHandler
from memory_vault.workers.source_file_received import (
    create_source_file_received_handler,
)


def create_outbox_handlers(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    storage: ObjectStorage,
    telegram_downloader: TelegramFileDownloader,
    max_object_bytes: int,
    temp_dir: Path | None = None,
) -> dict[str, OutboxEventHandler]:
    """Return the ``event_type`` -> handler registry for the outbox worker.

    Every registered handler must follow the ``OutboxEventHandler`` contract:
    be idempotent, propagate ``asyncio.CancelledError``, and avoid blocking the
    event loop (a blocked loop also blocks the lease heartbeat).
    """
    return {
        MESSAGE_RECEIVED_EVENT_TYPE: create_message_received_handler(session_factory),
        SOURCE_FILE_RECEIVED_EVENT_TYPE: create_source_file_received_handler(
            session_factory,
            storage=storage,
            downloader=telegram_downloader,
            max_object_bytes=max_object_bytes,
            temp_dir=temp_dir,
        ),
        EXTRACTION_REQUESTED_EVENT_TYPE: create_extraction_requested_handler(
            session_factory,
            storage=storage,
            temp_dir=temp_dir,
        ),
        CHUNKING_REQUESTED_EVENT_TYPE: create_chunking_requested_handler(session_factory),
        CONTENT_CHUNKED_EVENT_TYPE: create_content_chunked_handler(),
    }
