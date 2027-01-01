"""Completion ack outbox handler for ``content.chunked`` events."""

import logging
import re
import uuid

from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.services.content_chunking import CHUNKING_PAYLOAD_INVALID
from memory_vault.services.outbox import PermanentOutboxError
from memory_vault.workers.outbox_worker import OutboxEventHandler

logger = logging.getLogger(__name__)

_CONFIG_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _invalid(event: OutboxEvent, reason: str) -> PermanentOutboxError:
    return PermanentOutboxError(
        f"{CHUNKING_PAYLOAD_INVALID}: event {event.id} {reason}",
        code=CHUNKING_PAYLOAD_INVALID,
    )


def _uuid_field(event: OutboxEvent, payload: dict[str, object], field: str) -> uuid.UUID:
    raw = payload.get(field)
    if not isinstance(raw, str):
        raise _invalid(event, f"payload has no string {field!r}")
    try:
        return uuid.UUID(raw)
    except ValueError as exc:
        raise _invalid(event, f"payload has an invalid {field!r}: {raw!r}") from exc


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


def _non_negative_int(event: OutboxEvent, payload: dict[str, object], field: str) -> int:
    raw = payload.get(field)
    if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
        raise _invalid(event, f"payload has no non-negative integer {field!r}")
    return raw


def create_content_chunked_handler() -> OutboxEventHandler:
    async def handle_content_chunked(event: OutboxEvent) -> None:
        payload = event.payload
        if not isinstance(payload, dict):
            raise _invalid(event, "has a non-object payload")
        chunk_set_id = _uuid_field(event, payload, "chunk_set_id")
        if chunk_set_id != event.aggregate_id:
            raise _invalid(event, "chunk_set_id does not match aggregate_id")
        content_extraction_id = _uuid_field(event, payload, "content_extraction_id")
        knowledge_item_id = _uuid_field(event, payload, "knowledge_item_id")
        chunk_count = _positive_int(event, payload, "chunk_count")
        total_tokens = _non_negative_int(event, payload, "total_tokens")
        _non_empty_string(event, payload, "strategy_name")
        _positive_int(event, payload, "strategy_version")
        _non_empty_string(event, payload, "tokenizer_name")
        _positive_int(event, payload, "tokenizer_version")
        config_hash = payload.get("config_hash")
        if not isinstance(config_hash, str) or not _CONFIG_HASH_RE.fullmatch(config_hash):
            raise _invalid(event, "payload has no valid config_hash")

        logger.info(
            "Chunked content available: chunk set %s for extraction %s "
            "(item %s, %s chunks, %s tokens)",
            chunk_set_id,
            content_extraction_id,
            knowledge_item_id,
            chunk_count,
            total_tokens,
        )

    return handle_content_chunked
