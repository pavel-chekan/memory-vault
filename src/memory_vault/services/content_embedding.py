"""Content embedding service: batched provider calls and atomic persistence."""

import asyncio
import hashlib
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.content.embeddings import (
    DEFAULT_EMBEDDING_SPEC,
    EmbeddingIncompleteSetError,
    EmbeddingInputTooLongError,
    EmbeddingPipelineConfig,
    EmbeddingProvider,
    EmbeddingPurpose,
    EmbeddingRateLimitError,
    EmbeddingSpec,
    EmbeddingTimeoutError,
    RetryableEmbeddingError,
    TerminalEmbeddingError,
    validate_embeddings,
)
from memory_vault.repositories.chunk_embeddings import (
    ChunkEmbeddingRepository,
    ChunkEmbeddingSetRepository,
)
from memory_vault.repositories.content_chunks import (
    ContentChunkRepository,
    ContentChunkSetRepository,
)
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.services.outbox import PermanentOutboxError

logger = logging.getLogger(__name__)

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")

EMBEDDING_REQUESTED_EVENT_TYPE = "embedding.requested"
EMBEDDINGS_COMPLETED_EVENT_TYPE = "embeddings.completed"
CONTENT_CHUNK_SET_AGGREGATE_TYPE = "content_chunk_set"
CHUNK_EMBEDDING_SET_AGGREGATE_TYPE = "chunk_embedding_set"

EMBEDDING_PAYLOAD_INVALID = "EMBEDDING_PAYLOAD_INVALID"
EMBEDDING_PAYLOAD_MISMATCH = "EMBEDDING_PAYLOAD_MISMATCH"
EMBEDDING_SPEC_MISMATCH = "EMBEDDING_SPEC_MISMATCH"
EMBEDDING_SOURCE_INVALID = "EMBEDDING_SOURCE_INVALID"


class ContentEmbeddingOutcome(StrEnum):
    COMPLETED = "COMPLETED"
    ALREADY_COMPLETED = "ALREADY_COMPLETED"
    CHUNK_SET_MISSING = "CHUNK_SET_MISSING"


@dataclass(frozen=True, slots=True)
class ContentEmbeddingResult:
    outcome: ContentEmbeddingOutcome
    chunk_embedding_set_id: uuid.UUID | None = None
    chunk_count: int | None = None


def build_embedding_requested_payload(
    *,
    chunk_set_id: uuid.UUID,
    content_extraction_id: uuid.UUID,
    knowledge_item_id: uuid.UUID,
    chunk_count: int,
    spec: EmbeddingSpec = DEFAULT_EMBEDDING_SPEC,
) -> dict[str, Any]:
    return {
        "chunk_set_id": str(chunk_set_id),
        "content_extraction_id": str(content_extraction_id),
        "knowledge_item_id": str(knowledge_item_id),
        "chunk_count": chunk_count,
        "provider": spec.provider,
        "model": spec.canonical_model,
        "dimensions": spec.dimensions,
        "spec_hash": spec.spec_hash,
    }


def build_embeddings_completed_payload(
    *,
    chunk_embedding_set_id: uuid.UUID,
    chunk_set_id: uuid.UUID,
    content_extraction_id: uuid.UUID,
    knowledge_item_id: uuid.UUID,
    chunk_count: int,
    spec: EmbeddingSpec = DEFAULT_EMBEDDING_SPEC,
) -> dict[str, Any]:
    return {
        "chunk_embedding_set_id": str(chunk_embedding_set_id),
        "chunk_set_id": str(chunk_set_id),
        "content_extraction_id": str(content_extraction_id),
        "knowledge_item_id": str(knowledge_item_id),
        "chunk_count": chunk_count,
        "provider": spec.provider,
        "model": spec.canonical_model,
        "dimensions": spec.dimensions,
        "spec_hash": spec.spec_hash,
    }


@dataclass(frozen=True, slots=True)
class _MissingChunk:
    chunk_id: uuid.UUID
    content: str
    content_hash: str


@dataclass(frozen=True, slots=True)
class _EmbedSnapshot:
    embedding_set_id: uuid.UUID
    chunk_set_id: uuid.UUID
    content_extraction_id: uuid.UUID
    knowledge_item_id: uuid.UUID
    chunk_count: int
    missing: list[_MissingChunk]


class ContentEmbeddingService:
    """Generate and persist embeddings for one chunk set using short transactions."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        provider: EmbeddingProvider,
        config: EmbeddingPipelineConfig = EmbeddingPipelineConfig(),  # noqa: B008
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.provider = provider
        self.config = config
        self._sleep = sleep
        self._semaphore = semaphore or asyncio.Semaphore(config.max_concurrency)

    async def embed_chunk_set(
        self,
        chunk_set_id: uuid.UUID,
        *,
        content_extraction_id: uuid.UUID,
        knowledge_item_id: uuid.UUID,
    ) -> ContentEmbeddingResult:
        try:
            return await self._embed_chunk_set(
                chunk_set_id,
                content_extraction_id=content_extraction_id,
                knowledge_item_id=knowledge_item_id,
            )
        except asyncio.CancelledError:
            raise
        except TerminalEmbeddingError as exc:
            raise PermanentOutboxError(
                f"{exc.code}: {exc.message}" if exc.message else exc.code,
                code=exc.code,
            ) from exc
        except RetryableEmbeddingError:
            raise

    async def _embed_chunk_set(
        self,
        chunk_set_id: uuid.UUID,
        *,
        content_extraction_id: uuid.UUID,
        knowledge_item_id: uuid.UUID,
    ) -> ContentEmbeddingResult:
        phase = await self._read_phase(
            chunk_set_id,
            content_extraction_id=content_extraction_id,
            knowledge_item_id=knowledge_item_id,
        )
        if isinstance(phase, ContentEmbeddingResult):
            return phase

        spec = self.provider.spec
        for start in range(0, len(phase.missing), self.config.batch_size):
            batch = phase.missing[start : start + self.config.batch_size]
            vectors = await self._embed_batch([chunk.content for chunk in batch])
            wrote = await self._write_batch(phase.embedding_set_id, batch, vectors, spec)
            if wrote is not None:
                return wrote

        return await self._finalize(phase, spec)

    async def _read_phase(
        self,
        chunk_set_id: uuid.UUID,
        *,
        content_extraction_id: uuid.UUID,
        knowledge_item_id: uuid.UUID,
    ) -> _EmbedSnapshot | ContentEmbeddingResult:
        spec = self.provider.spec
        async with self.session_factory() as session:
            async with session.begin():
                chunk_set = await ContentChunkSetRepository(session).get_by_id(chunk_set_id)
                if chunk_set is None:
                    return ContentEmbeddingResult(ContentEmbeddingOutcome.CHUNK_SET_MISSING)
                if (
                    chunk_set.content_extraction_id != content_extraction_id
                    or chunk_set.knowledge_item_id != knowledge_item_id
                ):
                    raise TerminalEmbeddingError(
                        "chunk set does not match the event payload identifiers",
                        code=EMBEDDING_PAYLOAD_MISMATCH,
                    )

                chunks = await ContentChunkRepository(session).list_for_set(chunk_set_id)
                if len(chunks) != chunk_set.chunk_count:
                    raise TerminalEmbeddingError(
                        f"chunk set has {chunk_set.chunk_count} chunks declared but "
                        f"{len(chunks)} stored",
                        code=EMBEDDING_SOURCE_INVALID,
                    )
                for chunk in chunks:
                    if not chunk.content:
                        raise TerminalEmbeddingError(
                            f"chunk {chunk.id} has empty content",
                            code=EMBEDDING_SOURCE_INVALID,
                        )
                    expected_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
                    if (
                        not _HASH_RE.fullmatch(chunk.content_hash)
                        or chunk.content_hash != expected_hash
                    ):
                        raise TerminalEmbeddingError(
                            f"chunk {chunk.id} has an invalid content_hash",
                            code=EMBEDDING_SOURCE_INVALID,
                        )

                sets_repo = ChunkEmbeddingSetRepository(session)
                created = await sets_repo.create_if_absent(
                    chunk_set_id=chunk_set_id,
                    provider=spec.provider,
                    model=spec.canonical_model,
                    dimensions=spec.dimensions,
                    spec_hash=spec.spec_hash,
                )
                parent = created
                if parent is None:
                    parent = await sets_repo.get_by_identity(chunk_set_id, spec.spec_hash)
                if parent is None:
                    raise RuntimeError("embedding set insert conflicted but no row is visible")
                if parent.completed_at is not None:
                    return ContentEmbeddingResult(
                        ContentEmbeddingOutcome.ALREADY_COMPLETED,
                        chunk_embedding_set_id=parent.id,
                        chunk_count=chunk_set.chunk_count,
                    )

                existing = await ChunkEmbeddingRepository(session).list_for_set(parent.id)
                existing_by_chunk = {row.chunk_id: row for row in existing}
                missing: list[_MissingChunk] = []
                for chunk in chunks:
                    row = existing_by_chunk.get(chunk.id)
                    if (
                        row is not None
                        and row.chunk_content_hash == chunk.content_hash
                        and row.dimensions == spec.dimensions
                    ):
                        continue
                    missing.append(
                        _MissingChunk(
                            chunk_id=chunk.id,
                            content=chunk.content,
                            content_hash=chunk.content_hash,
                        )
                    )
                for missing_chunk in missing:
                    if len(missing_chunk.content) > self.config.max_input_chars:
                        raise EmbeddingInputTooLongError(
                            f"chunk {missing_chunk.chunk_id} exceeds max_input_chars "
                            f"({self.config.max_input_chars})"
                        )

                return _EmbedSnapshot(
                    embedding_set_id=parent.id,
                    chunk_set_id=chunk_set_id,
                    content_extraction_id=chunk_set.content_extraction_id,
                    knowledge_item_id=chunk_set.knowledge_item_id,
                    chunk_count=chunk_set.chunk_count,
                    missing=missing,
                )

    async def _embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        spec = self.provider.spec
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            try:
                async with self._semaphore:
                    try:
                        async with asyncio.timeout(self.config.request_timeout_seconds):
                            raw = await self.provider.embed(
                                texts,
                                purpose=EmbeddingPurpose.DOCUMENT,
                            )
                    except TimeoutError as exc:
                        raise EmbeddingTimeoutError("embedding request timed out") from exc
                return validate_embeddings(
                    raw,
                    expected_count=len(texts),
                    dimensions=spec.dimensions,
                )
            except RetryableEmbeddingError as exc:
                if attempt == attempts - 1:
                    raise
                delay = min(
                    self.config.retry_base_delay_seconds * (2**attempt),
                    self.config.retry_max_delay_seconds,
                )
                if (
                    isinstance(exc, EmbeddingRateLimitError)
                    and exc.retry_after_seconds is not None
                    and exc.retry_after_seconds > 0
                ):
                    delay = min(
                        max(delay, exc.retry_after_seconds),
                        self.config.retry_max_delay_seconds,
                    )
                await self._sleep(delay)
        raise RuntimeError("embedding retry loop exited without a result")

    async def _write_batch(
        self,
        embedding_set_id: uuid.UUID,
        batch: list[_MissingChunk],
        vectors: list[tuple[float, ...]],
        spec: EmbeddingSpec,
    ) -> ContentEmbeddingResult | None:
        async with self.session_factory() as session:
            async with session.begin():
                parent = await ChunkEmbeddingSetRepository(session).get_by_id(embedding_set_id)
                if parent is None:
                    return ContentEmbeddingResult(ContentEmbeddingOutcome.CHUNK_SET_MISSING)
                rows = [
                    {
                        "embedding_set_id": embedding_set_id,
                        "chunk_id": chunk.chunk_id,
                        "dimensions": spec.dimensions,
                        "embedding": list(vector),
                        "chunk_content_hash": chunk.content_hash,
                    }
                    for chunk, vector in zip(batch, vectors, strict=True)
                ]
                await ChunkEmbeddingRepository(session).upsert_many(rows)
        return None

    async def _finalize(
        self,
        snapshot: _EmbedSnapshot,
        spec: EmbeddingSpec,
    ) -> ContentEmbeddingResult:
        async with self.session_factory() as session:
            async with session.begin():
                sets_repo = ChunkEmbeddingSetRepository(session)
                parent = await sets_repo.get_for_update(snapshot.embedding_set_id)
                if parent is None:
                    return ContentEmbeddingResult(ContentEmbeddingOutcome.CHUNK_SET_MISSING)
                chunk_set = await ContentChunkSetRepository(session).get_by_id(
                    snapshot.chunk_set_id
                )
                if chunk_set is None:
                    return ContentEmbeddingResult(ContentEmbeddingOutcome.CHUNK_SET_MISSING)
                if parent.completed_at is not None:
                    return ContentEmbeddingResult(
                        ContentEmbeddingOutcome.ALREADY_COMPLETED,
                        chunk_embedding_set_id=parent.id,
                        chunk_count=chunk_set.chunk_count,
                    )
                covered = await ChunkEmbeddingRepository(session).count_covered(
                    embedding_set_id=snapshot.embedding_set_id,
                    chunk_set_id=snapshot.chunk_set_id,
                    dimensions=spec.dimensions,
                )
                if covered != chunk_set.chunk_count:
                    raise EmbeddingIncompleteSetError(
                        f"expected {chunk_set.chunk_count} embeddings, covered {covered}"
                    )
                await sets_repo.mark_completed(snapshot.embedding_set_id, datetime.now(UTC))
                await OutboxRepository(session).create(
                    event_type=EMBEDDINGS_COMPLETED_EVENT_TYPE,
                    aggregate_type=CHUNK_EMBEDDING_SET_AGGREGATE_TYPE,
                    aggregate_id=snapshot.embedding_set_id,
                    payload=build_embeddings_completed_payload(
                        chunk_embedding_set_id=snapshot.embedding_set_id,
                        chunk_set_id=snapshot.chunk_set_id,
                        content_extraction_id=snapshot.content_extraction_id,
                        knowledge_item_id=snapshot.knowledge_item_id,
                        chunk_count=chunk_set.chunk_count,
                        spec=spec,
                    ),
                )
                return ContentEmbeddingResult(
                    ContentEmbeddingOutcome.COMPLETED,
                    chunk_embedding_set_id=snapshot.embedding_set_id,
                    chunk_count=chunk_set.chunk_count,
                )
