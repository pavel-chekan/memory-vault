"""Thin outbox adapter for ``message.received`` events.

The handler only validates the payload, calls the knowledge-item service and
logs the outcome; the service owns the transaction, idempotency and the
persistence of the knowledge item. No broad exception handling is allowed
here.
"""

import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.services.knowledge_items import (
    KnowledgeItemOutcome,
    KnowledgeItemService,
)
from memory_vault.workers.outbox_worker import OutboxEventHandler

logger = logging.getLogger(__name__)


def _saved_message_id(event: OutboxEvent) -> uuid.UUID:
    """Extract and validate the ``saved_message_id`` from the event payload.

    Malformed payloads raise ``ValueError`` so the worker records the event as
    failed instead of silently dropping it. The payload id must also match
    ``aggregate_id`` because the producer writes both from the same message.
    """
    payload = event.payload

    if not isinstance(payload, dict):
        raise ValueError(f"Outbox event {event.id} has a non-object payload")

    raw_message_id = payload.get("saved_message_id")

    if not isinstance(raw_message_id, str):
        raise ValueError(f"Outbox event {event.id} payload has no string 'saved_message_id'")

    try:
        message_id = uuid.UUID(raw_message_id)
    except ValueError as exc:
        raise ValueError(
            f"Outbox event {event.id} payload has an invalid 'saved_message_id': {raw_message_id!r}"
        ) from exc

    if message_id != event.aggregate_id:
        raise ValueError(
            f"Outbox event {event.id} 'saved_message_id' {message_id} "
            f"does not match aggregate_id {event.aggregate_id}"
        )

    return message_id


def create_message_received_handler(
    session_factory: async_sessionmaker[AsyncSession],
) -> OutboxEventHandler:
    """Build the ``message.received`` handler.

    The handler is a thin adapter: validation, one service call and outcome
    logging. The service owns the transaction and idempotency; repeating a
    delivery therefore has no side effects. A missing message (for example
    deleted through ``ON DELETE CASCADE``) is logged and treated as processed,
    because retrying cannot bring the row back.
    """

    async def handle_message_received(event: OutboxEvent) -> None:
        message_id = _saved_message_id(event)

        async with session_factory(expire_on_commit=False) as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message_id)

        if result.outcome is KnowledgeItemOutcome.CREATED:
            if result.item is not None:
                logger.info(
                    "Created knowledge item %s for saved message %s",
                    result.item.id,
                    message_id,
                )
            else:
                logger.info("Created a knowledge item for saved message %s", message_id)
            return

        if result.outcome is KnowledgeItemOutcome.ALREADY_EXISTS:
            logger.info(
                "Knowledge item for saved message %s already exists; nothing to do",
                message_id,
            )
            return

        if result.outcome is KnowledgeItemOutcome.MESSAGE_MISSING:
            logger.warning(
                "Saved message %s for outbox event %s no longer exists",
                message_id,
                event.id,
            )
            return

        if result.outcome is KnowledgeItemOutcome.EMPTY_CONTENT:
            logger.info(
                "Saved message %s has empty content after normalization; skipped",
                message_id,
            )
            return

        raise RuntimeError(f"Unhandled knowledge item outcome: {result.outcome!r}")

    return handle_message_received
