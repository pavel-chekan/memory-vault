"""Thin outbox adapter for ``extraction.requested`` events.

The handler only validates the payload, calls the content-extraction service
and logs the outcome; the service owns the transaction, idempotency and the
persistence of the extraction. Malformed payloads raise
``PermanentOutboxError`` before any database session is opened, so they are
marked failed without retries. No broad exception handling is allowed here.
"""

import logging
import uuid
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.services.content_extraction import (
    ContentExtractionOutcome,
    ContentExtractionService,
)
from memory_vault.services.outbox import PermanentOutboxError
from memory_vault.storage.protocol import ObjectStorage
from memory_vault.workers.outbox_worker import OutboxEventHandler

logger = logging.getLogger(__name__)


def _knowledge_item_id(event: OutboxEvent) -> uuid.UUID:
    payload = event.payload

    if not isinstance(payload, dict):
        raise PermanentOutboxError(f"Outbox event {event.id} has a non-object payload")

    raw_item_id = payload.get("knowledge_item_id")

    if not isinstance(raw_item_id, str):
        raise PermanentOutboxError(
            f"Outbox event {event.id} payload has no string 'knowledge_item_id'"
        )

    try:
        item_id = uuid.UUID(raw_item_id)
    except ValueError as exc:
        raise PermanentOutboxError(
            f"Outbox event {event.id} payload has an invalid 'knowledge_item_id': {raw_item_id!r}"
        ) from exc

    if item_id != event.aggregate_id:
        raise PermanentOutboxError(
            f"Outbox event {event.id} 'knowledge_item_id' {item_id} "
            f"does not match aggregate_id {event.aggregate_id}"
        )

    return item_id


def create_extraction_requested_handler(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    storage: ObjectStorage | None = None,
    temp_dir: Path | None = None,
) -> OutboxEventHandler:
    async def handle_extraction_requested(event: OutboxEvent) -> None:
        item_id = _knowledge_item_id(event)

        async with session_factory(expire_on_commit=False) as session:
            result = await ContentExtractionService(
                session,
                storage=storage,
                temp_dir=temp_dir,
            ).extract_for_item(item_id)

        if result.outcome is ContentExtractionOutcome.PERSISTED:
            logger.info(
                "Persisted %s extraction for knowledge item %s",
                result.status,
                item_id,
            )
            return

        if result.outcome is ContentExtractionOutcome.ALREADY_EXISTS:
            logger.info(
                "Content extraction for knowledge item %s already exists "
                "(status=%s); nothing to do",
                item_id,
                result.status,
            )
            return

        if result.outcome is ContentExtractionOutcome.ITEM_MISSING:
            logger.warning(
                "Knowledge item %s for outbox event %s no longer exists",
                item_id,
                event.id,
            )
            return

        raise RuntimeError(f"Unhandled content extraction outcome: {result.outcome!r}")

    return handle_extraction_requested
