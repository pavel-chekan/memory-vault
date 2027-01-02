"""Outbox adapter for ``embedding.requested`` events."""

import asyncio
import logging
import re
import uuid

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.content.embeddings import (
    EmbeddingPipelineConfig,
    EmbeddingProvider,
)
from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.services.content_embedding import (
    EMBEDDING_PAYLOAD_INVALID,
    EMBEDDING_SPEC_MISMATCH,
    ContentEmbeddingOutcome,
    ContentEmbeddingService,
)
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


def _validate_payload(
    event: OutboxEvent,
    provider: EmbeddingProvider,
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    payload = event.payload
    if not isinstance(payload, dict):
        raise _invalid(event, "has a non-object payload")

    chunk_set_id = _uuid_field(event, payload, "chunk_set_id")
    if chunk_set_id != event.aggregate_id:
        raise _invalid(event, "chunk_set_id does not match aggregate_id")
    content_extraction_id = _uuid_field(event, payload, "content_extraction_id")
    knowledge_item_id = _uuid_field(event, payload, "knowledge_item_id")
    _positive_int(event, payload, "chunk_count")
    provider_name = _non_empty_string(event, payload, "provider")
    model = _non_empty_string(event, payload, "model")
    dimensions = _positive_int(event, payload, "dimensions")
    spec_hash = payload.get("spec_hash")
    if not isinstance(spec_hash, str) or not _HASH_RE.fullmatch(spec_hash):
        raise _invalid(event, "payload has no valid spec_hash")

    spec = provider.spec
    if (
        provider_name != spec.provider
        or model != spec.canonical_model
        or dimensions != spec.dimensions
        or spec_hash != spec.spec_hash
    ):
        raise PermanentOutboxError(
            f"{EMBEDDING_SPEC_MISMATCH}: event {event.id} embedding spec fields do not "
            "match the configured provider spec",
            code=EMBEDDING_SPEC_MISMATCH,
        )
    return chunk_set_id, content_extraction_id, knowledge_item_id


def create_embedding_requested_handler(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    provider: EmbeddingProvider,
    config: EmbeddingPipelineConfig = EmbeddingPipelineConfig(),  # noqa: B008
) -> OutboxEventHandler:
    semaphore = asyncio.Semaphore(config.max_concurrency)
    service = ContentEmbeddingService(
        session_factory,
        provider=provider,
        config=config,
        semaphore=semaphore,
    )
    spec = provider.spec

    async def handle_embedding_requested(event: OutboxEvent) -> None:
        chunk_set_id, content_extraction_id, knowledge_item_id = _validate_payload(
            event,
            provider,
        )
        result = await service.embed_chunk_set(
            chunk_set_id,
            content_extraction_id=content_extraction_id,
            knowledge_item_id=knowledge_item_id,
        )

        if result.outcome is ContentEmbeddingOutcome.COMPLETED:
            logger.info(
                "Created embedding set %s for chunk set %s (%s chunks, %s/%s/%s)",
                result.chunk_embedding_set_id,
                chunk_set_id,
                result.chunk_count,
                spec.provider,
                spec.canonical_model,
                spec.dimensions,
            )
            return

        if result.outcome is ContentEmbeddingOutcome.ALREADY_COMPLETED:
            logger.info(
                "Embedding set %s for chunk set %s is already complete; nothing to do",
                result.chunk_embedding_set_id,
                chunk_set_id,
            )
            return

        if result.outcome is ContentEmbeddingOutcome.CHUNK_SET_MISSING:
            logger.warning(
                "Chunk set %s for outbox event %s no longer exists",
                chunk_set_id,
                event.id,
            )
            return

        raise RuntimeError(f"Unhandled embedding outcome: {result.outcome!r}")

    return handle_embedding_requested
