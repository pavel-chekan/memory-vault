"""Outbox adapter for ``chunking.requested`` events."""

import logging
import re
import uuid

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.content.chunking import CHUNKING_SPECS, ChunkingSpec
from memory_vault.content.embeddings import DEFAULT_EMBEDDING_SPEC, EmbeddingSpec
from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.services.content_chunking import (
    CHUNKING_PAYLOAD_INVALID,
    CHUNKING_SPEC_MISMATCH,
    CHUNKING_SPEC_UNSUPPORTED,
    ContentChunkingOutcome,
    ContentChunkingService,
)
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


def _validate_payload(
    event: OutboxEvent,
) -> tuple[uuid.UUID, uuid.UUID, ChunkingSpec | None, dict[str, object]]:
    payload = event.payload
    if not isinstance(payload, dict):
        raise _invalid(event, "has a non-object payload")

    content_extraction_id = _uuid_field(event, payload, "content_extraction_id")
    if content_extraction_id != event.aggregate_id:
        raise _invalid(event, "content_extraction_id does not match aggregate_id")
    knowledge_item_id = _uuid_field(event, payload, "knowledge_item_id")
    strategy_name = _non_empty_string(event, payload, "strategy_name")
    strategy_version = _positive_int(event, payload, "strategy_version")
    tokenizer_name = _non_empty_string(event, payload, "tokenizer_name")
    tokenizer_version = _positive_int(event, payload, "tokenizer_version")
    config_hash = payload.get("config_hash")
    if not isinstance(config_hash, str) or not _CONFIG_HASH_RE.fullmatch(config_hash):
        raise _invalid(event, "payload has no valid config_hash")

    resolved = CHUNKING_SPECS.get((strategy_name, strategy_version))
    if resolved is None:
        raise PermanentOutboxError(
            f"{CHUNKING_SPEC_UNSUPPORTED}: event {event.id} references unsupported "
            f"chunking spec {strategy_name!r} version {strategy_version}",
            code=CHUNKING_SPEC_UNSUPPORTED,
        )
    if (
        tokenizer_name != resolved.tokenizer_name
        or tokenizer_version != resolved.tokenizer_version
        or config_hash != resolved.config_hash
    ):
        raise PermanentOutboxError(
            f"{CHUNKING_SPEC_MISMATCH}: event {event.id} spec fields do not match "
            f"registered spec {strategy_name!r} version {strategy_version}",
            code=CHUNKING_SPEC_MISMATCH,
        )
    return content_extraction_id, knowledge_item_id, resolved, payload


def create_chunking_requested_handler(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    spec: ChunkingSpec | None = None,
    embedding_spec: EmbeddingSpec = DEFAULT_EMBEDDING_SPEC,
) -> OutboxEventHandler:
    async def handle_chunking_requested(event: OutboxEvent) -> None:
        content_extraction_id, knowledge_item_id, resolved, _payload = _validate_payload(event)
        if spec is not None:
            if (
                spec.strategy_name != event.payload["strategy_name"]
                or spec.strategy_version != event.payload["strategy_version"]
                or spec.tokenizer_name != event.payload["tokenizer_name"]
                or spec.tokenizer_version != event.payload["tokenizer_version"]
                or spec.config_hash != event.payload["config_hash"]
            ):
                raise PermanentOutboxError(
                    f"{CHUNKING_SPEC_MISMATCH}: event {event.id} spec fields do not "
                    "match the configured spec",
                    code=CHUNKING_SPEC_MISMATCH,
                )
            resolved = spec

        assert resolved is not None
        async with session_factory(expire_on_commit=False) as session:
            result = await ContentChunkingService(
                session,
                spec=resolved,
                embedding_spec=embedding_spec,
            ).chunk_extraction(
                content_extraction_id,
                knowledge_item_id=knowledge_item_id,
            )

        if result.outcome is ContentChunkingOutcome.CREATED:
            logger.info(
                "Created chunk set %s for content extraction %s (%s chunks, %s tokens)",
                result.chunk_set_id,
                content_extraction_id,
                result.chunk_count,
                result.total_tokens,
            )
            return

        if result.outcome is ContentChunkingOutcome.ALREADY_EXISTS:
            logger.info(
                "Chunk set for content extraction %s and config %s already exists; nothing to do",
                content_extraction_id,
                resolved.config_hash,
            )
            return

        if result.outcome is ContentChunkingOutcome.EXTRACTION_MISSING:
            logger.warning(
                "Content extraction %s for outbox event %s no longer exists",
                content_extraction_id,
                event.id,
            )
            return

        raise RuntimeError(f"Unhandled chunking outcome: {result.outcome!r}")

    return handle_chunking_requested
