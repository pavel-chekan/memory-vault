"""Completion ack outbox handler for ``embeddings.completed`` events."""

import logging
import re
import uuid

from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.services.content_embedding import EMBEDDING_PAYLOAD_INVALID
from memory_vault.services.outbox import PermanentOutboxError
from memory_vault.workers.outbox_worker import OutboxEventHandler

logger = logging.getLogger(__name__)

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _invalid(event: OutboxEvent, reason: str) -> PermanentOutboxError:
    return PermanentOutboxError(
        f"{EMBEDDING_PAYLOAD_INVALID}: event {event.id} {reason}",
        code=EMBEDDING_PAYLOAD_INVALID,
    )


def _uuid_field(event: OutboxEvent, payload: dict[str, object], field: str) -> uuid.UUID:
    raw = payload.get(field)
    if not isinstance(raw, str):
        raise _invalid(event, f"payload has no string {field!r}")
    try:
        return uuid.UUID(raw)
    except ValueError as exc:
        raise _invalid(event, f"payload has an invalid {field!r}") from exc


def _non_empty_string(event: OutboxEvent, payload: dict[str, object], field: str) -> str:
    raw = payload.get(field)
    if not isinstance(raw, str) or not raw:
        raise _invalid(event, f"payload has no non-empty string {field!r}")
    return raw


def _positive_int(event: OutboxEvent, payload: dict[str, object], field: str) -> int:
    raw = payload.get(field)
    if not isinstance(raw, int) or isinstance(raw, bool) or raw <= 0:
        raise _invalid(event, f"payload has no positive integer {field!r}")
    return raw


def create_embeddings_completed_handler() -> OutboxEventHandler:
    async def handle_embeddings_completed(event: OutboxEvent) -> None:
        payload = event.payload
        if not isinstance(payload, dict):
            raise _invalid(event, "has a non-object payload")
        embedding_set_id = _uuid_field(event, payload, "chunk_embedding_set_id")
        if embedding_set_id != event.aggregate_id:
            raise _invalid(event, "chunk_embedding_set_id does not match aggregate_id")
        chunk_set_id = _uuid_field(event, payload, "chunk_set_id")
        content_extraction_id = _uuid_field(event, payload, "content_extraction_id")
        knowledge_item_id = _uuid_field(event, payload, "knowledge_item_id")
        chunk_count = _positive_int(event, payload, "chunk_count")
        _non_empty_string(event, payload, "provider")
        _non_empty_string(event, payload, "model")
        _positive_int(event, payload, "dimensions")
        spec_hash = payload.get("spec_hash")
        if not isinstance(spec_hash, str) or not _HASH_RE.fullmatch(spec_hash):
            raise _invalid(event, "payload has no valid spec_hash")

        logger.info(
            "Embeddings available: embedding set %s for chunk set %s "
            "(extraction %s, item %s, %s chunks, %s/%s/%s)",
            embedding_set_id,
            chunk_set_id,
            content_extraction_id,
            knowledge_item_id,
            chunk_count,
            payload["provider"],
            payload["model"],
            payload["dimensions"],
        )

    return handle_embeddings_completed
