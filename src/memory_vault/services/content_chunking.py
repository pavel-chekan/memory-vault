"""Content chunking service: atomic chunk-set persistence and outbox events."""

import asyncio
import copy
import hashlib
import logging
import re
import uuid
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.content.chunking import (
    CURRENT_CHUNKING_SPEC,
    ChunkingSpec,
    PageSpan,
    RetryableChunkingError,
    TerminalChunkingError,
    build_strategy,
    parse_pdf_page_spans,
)
from memory_vault.content.embeddings import DEFAULT_EMBEDDING_SPEC, EmbeddingSpec
from memory_vault.content.extraction import ExtractionStatus, ExtractorType
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.repositories.content_chunks import (
    ContentChunkRepository,
    ContentChunkSetRepository,
)
from memory_vault.repositories.content_extractions import ContentExtractionRepository
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.services.content_embedding import (
    EMBEDDING_REQUESTED_EVENT_TYPE,
    build_embedding_requested_payload,
)
from memory_vault.services.outbox import PermanentOutboxError

logger = logging.getLogger(__name__)

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")

CHUNKING_REQUESTED_EVENT_TYPE = "chunking.requested"
CONTENT_CHUNKED_EVENT_TYPE = "content.chunked"
CONTENT_EXTRACTION_AGGREGATE_TYPE = "content_extraction"
CONTENT_CHUNK_SET_AGGREGATE_TYPE = "content_chunk_set"

CHUNKING_PAYLOAD_INVALID = "CHUNKING_PAYLOAD_INVALID"
CHUNKING_PAYLOAD_MISMATCH = "CHUNKING_PAYLOAD_MISMATCH"
CHUNKING_SPEC_UNSUPPORTED = "CHUNKING_SPEC_UNSUPPORTED"
CHUNKING_SPEC_MISMATCH = "CHUNKING_SPEC_MISMATCH"
CHUNKING_SOURCE_NOT_SUCCESS = "CHUNKING_SOURCE_NOT_SUCCESS"
CHUNKING_SOURCE_INVALID = "CHUNKING_SOURCE_INVALID"
CHUNKING_SOURCE_METADATA_INVALID = "CHUNKING_SOURCE_METADATA_INVALID"
CHUNKING_EMPTY_CONTENT = "CHUNKING_EMPTY_CONTENT"
CHUNKING_MEMORY = "CHUNKING_MEMORY"
CHUNKING_SOURCE_CHANGED = "CHUNKING_SOURCE_CHANGED"


class ContentChunkingOutcome(StrEnum):
    CREATED = "CREATED"
    ALREADY_EXISTS = "ALREADY_EXISTS"
    EXTRACTION_MISSING = "EXTRACTION_MISSING"


@dataclass(frozen=True, slots=True)
class ContentChunkingResult:
    outcome: ContentChunkingOutcome
    chunk_set_id: uuid.UUID | None = None
    chunk_count: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class _ExtractionSnapshot:
    id: uuid.UUID
    knowledge_item_id: uuid.UUID
    extractor_type: ExtractorType | None
    content: str
    content_hash: str
    title: str | None
    metadata: dict[str, Any]


def build_chunking_requested_payload(
    *,
    content_extraction_id: uuid.UUID,
    knowledge_item_id: uuid.UUID,
    spec: ChunkingSpec = CURRENT_CHUNKING_SPEC,
) -> dict[str, Any]:
    return {
        "content_extraction_id": str(content_extraction_id),
        "knowledge_item_id": str(knowledge_item_id),
        "strategy_name": spec.strategy_name,
        "strategy_version": spec.strategy_version,
        "tokenizer_name": spec.tokenizer_name,
        "tokenizer_version": spec.tokenizer_version,
        "config_hash": spec.config_hash,
    }


def build_content_chunked_payload(
    *,
    chunk_set_id: uuid.UUID,
    content_extraction_id: uuid.UUID,
    knowledge_item_id: uuid.UUID,
    chunk_count: int,
    total_tokens: int,
    spec: ChunkingSpec = CURRENT_CHUNKING_SPEC,
) -> dict[str, Any]:
    return {
        "chunk_set_id": str(chunk_set_id),
        "content_extraction_id": str(content_extraction_id),
        "knowledge_item_id": str(knowledge_item_id),
        "chunk_count": chunk_count,
        "total_tokens": total_tokens,
        "strategy_name": spec.strategy_name,
        "strategy_version": spec.strategy_version,
        "tokenizer_name": spec.tokenizer_name,
        "tokenizer_version": spec.tokenizer_version,
        "config_hash": spec.config_hash,
    }


class ContentChunkingService:
    """Build and atomically persist a chunk set for a SUCCESS extraction."""

    def __init__(
        self,
        session: AsyncSession,
        spec: ChunkingSpec = CURRENT_CHUNKING_SPEC,
        embedding_spec: EmbeddingSpec = DEFAULT_EMBEDDING_SPEC,
    ) -> None:
        self.session = session
        self.spec = spec
        self.embedding_spec = embedding_spec
        self.extractions = ContentExtractionRepository(session)
        self.chunk_sets = ContentChunkSetRepository(session)
        self.chunks = ContentChunkRepository(session)
        self.outbox = OutboxRepository(session)

    async def chunk_extraction(
        self,
        content_extraction_id: uuid.UUID,
        knowledge_item_id: uuid.UUID,
    ) -> ContentChunkingResult:
        try:
            snapshot = await self._read_snapshot(
                content_extraction_id,
                knowledge_item_id=knowledge_item_id,
            )
            if isinstance(snapshot, ContentChunkingResult):
                return snapshot

            rows, total_tokens = await asyncio.to_thread(
                self._compute_chunks,
                snapshot,
                self.spec,
            )

            async with self.session.begin():
                extraction = await self.extractions.get_for_update(content_extraction_id)
                if extraction is None:
                    return ContentChunkingResult(ContentChunkingOutcome.EXTRACTION_MISSING)
                if (
                    extraction.status is not ExtractionStatus.SUCCESS
                    or extraction.knowledge_item_id != snapshot.knowledge_item_id
                    or extraction.content_hash != snapshot.content_hash
                    or extraction.content != snapshot.content
                ):
                    raise RetryableChunkingError(
                        CHUNKING_SOURCE_CHANGED,
                        "content extraction changed during chunking",
                    )

                chunk_set = await self.chunk_sets.create_if_absent(
                    content_extraction_id=snapshot.id,
                    knowledge_item_id=snapshot.knowledge_item_id,
                    strategy_name=self.spec.strategy_name,
                    strategy_version=self.spec.strategy_version,
                    tokenizer_name=self.spec.tokenizer_name,
                    tokenizer_version=self.spec.tokenizer_version,
                    target_tokens=self.spec.config.target_tokens,
                    max_tokens=self.spec.config.max_tokens,
                    overlap_tokens=self.spec.config.overlap_tokens,
                    config_hash=self.spec.config_hash,
                    chunk_count=len(rows),
                    total_tokens=total_tokens,
                    source_content_hash=snapshot.content_hash,
                    source_title=snapshot.title,
                    source_metadata=copy.deepcopy(snapshot.metadata),
                )
                if chunk_set is None:
                    existing = await self.chunk_sets.get_by_identity(
                        snapshot.id,
                        self.spec.config_hash,
                    )
                    return ContentChunkingResult(
                        ContentChunkingOutcome.ALREADY_EXISTS,
                        chunk_set_id=existing.id if existing is not None else None,
                        chunk_count=existing.chunk_count if existing is not None else None,
                        total_tokens=existing.total_tokens if existing is not None else None,
                    )

                for row in rows:
                    row["chunk_set_id"] = chunk_set.id
                await self.chunks.insert_many(rows)
                inserted = await self.chunks.count_for_set(chunk_set.id)
                if inserted != len(rows):
                    raise RuntimeError(
                        f"expected {len(rows)} chunks for set {chunk_set.id}, found {inserted}"
                    )

                await self.outbox.create(
                    event_type=CONTENT_CHUNKED_EVENT_TYPE,
                    aggregate_type=CONTENT_CHUNK_SET_AGGREGATE_TYPE,
                    aggregate_id=chunk_set.id,
                    payload=build_content_chunked_payload(
                        chunk_set_id=chunk_set.id,
                        content_extraction_id=snapshot.id,
                        knowledge_item_id=snapshot.knowledge_item_id,
                        chunk_count=chunk_set.chunk_count,
                        total_tokens=chunk_set.total_tokens,
                        spec=self.spec,
                    ),
                )
                await self.outbox.create(
                    event_type=EMBEDDING_REQUESTED_EVENT_TYPE,
                    aggregate_type=CONTENT_CHUNK_SET_AGGREGATE_TYPE,
                    aggregate_id=chunk_set.id,
                    payload=build_embedding_requested_payload(
                        chunk_set_id=chunk_set.id,
                        content_extraction_id=snapshot.id,
                        knowledge_item_id=snapshot.knowledge_item_id,
                        chunk_count=chunk_set.chunk_count,
                        spec=self.embedding_spec,
                    ),
                )
                return ContentChunkingResult(
                    ContentChunkingOutcome.CREATED,
                    chunk_set_id=chunk_set.id,
                    chunk_count=chunk_set.chunk_count,
                    total_tokens=chunk_set.total_tokens,
                )
        except asyncio.CancelledError:
            raise
        except TerminalChunkingError as exc:
            raise PermanentOutboxError(
                f"{exc.code}: {exc.message}" if exc.message else exc.code,
                code=exc.code,
            ) from exc
        except RetryableChunkingError:
            raise
        except MemoryError as exc:
            raise RetryableChunkingError(CHUNKING_MEMORY, str(exc)) from exc

    async def _read_snapshot(
        self,
        content_extraction_id: uuid.UUID,
        *,
        knowledge_item_id: uuid.UUID,
    ) -> _ExtractionSnapshot | ContentChunkingResult:
        async with self.session.begin():
            extraction = await self.extractions.get_by_id(content_extraction_id)
            if extraction is None:
                return ContentChunkingResult(ContentChunkingOutcome.EXTRACTION_MISSING)
            if extraction.knowledge_item_id != knowledge_item_id:
                raise TerminalChunkingError(
                    CHUNKING_PAYLOAD_MISMATCH,
                    "knowledge_item_id does not match the extraction row",
                )
            if extraction.status is not ExtractionStatus.SUCCESS:
                raise TerminalChunkingError(
                    CHUNKING_SOURCE_NOT_SUCCESS,
                    f"content extraction status is {extraction.status.value}",
                )
            if extraction.content is None or extraction.content_hash is None:
                raise TerminalChunkingError(
                    CHUNKING_SOURCE_INVALID,
                    "SUCCESS content extraction is missing content or content_hash",
                )
            expected_hash = hashlib.sha256(extraction.content.encode("utf-8")).hexdigest()
            if (
                not _HASH_RE.fullmatch(extraction.content_hash)
                or extraction.content_hash != expected_hash
            ):
                raise TerminalChunkingError(
                    CHUNKING_SOURCE_INVALID,
                    "SUCCESS content extraction has an invalid content_hash",
                )
            existing = await self.chunk_sets.get_by_identity(
                content_extraction_id,
                self.spec.config_hash,
            )
            if existing is not None:
                return ContentChunkingResult(
                    ContentChunkingOutcome.ALREADY_EXISTS,
                    chunk_set_id=existing.id,
                    chunk_count=existing.chunk_count,
                    total_tokens=existing.total_tokens,
                )
            metadata = copy.deepcopy(extraction.extraction_metadata)
            if not isinstance(metadata, dict):
                raise TerminalChunkingError(
                    CHUNKING_SOURCE_INVALID,
                    "content extraction metadata is not an object",
                )
            return _ExtractionSnapshot(
                id=extraction.id,
                knowledge_item_id=extraction.knowledge_item_id,
                extractor_type=extraction.extractor_type,
                content=extraction.content,
                content_hash=extraction.content_hash,
                title=extraction.title,
                metadata=metadata,
            )

    @staticmethod
    def _compute_chunks(
        snapshot: _ExtractionSnapshot,
        spec: ChunkingSpec,
    ) -> tuple[list[dict[str, Any]], int]:
        try:
            strategy = build_strategy(spec)
            is_pdf = snapshot.extractor_type is ExtractorType.PDF
            page_spans: tuple[PageSpan, ...] = ()
            if is_pdf:
                page_spans = parse_pdf_page_spans(
                    snapshot.metadata,
                    len(snapshot.content),
                )
            chunks = strategy.chunk(snapshot.content, page_spans=page_spans)
            if not chunks:
                raise TerminalChunkingError(
                    CHUNKING_EMPTY_CONTENT,
                    "chunking produced no chunks",
                )
            rows: list[dict[str, Any]] = []
            total_tokens = 0
            for index, chunk in enumerate(chunks):
                if is_pdf and (chunk.page_start is None or chunk.page_end is None):
                    raise TerminalChunkingError(
                        CHUNKING_SOURCE_METADATA_INVALID,
                        "PDF chunk is missing page mapping",
                    )
                content = chunk.content
                rows.append(
                    {
                        "id": uuid.uuid4(),
                        "chunk_index": index,
                        "content": content,
                        "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                        "token_count": chunk.token_count,
                        "start_char": chunk.start_char,
                        "end_char": chunk.end_char,
                        "page_start": chunk.page_start,
                        "page_end": chunk.page_end,
                        "heading_path": [
                            {"level": heading.level, "text": heading.text}
                            for heading in chunk.heading_path
                        ],
                        "chunk_metadata": (
                            {"page_numbers": list(chunk.page_numbers)} if is_pdf else {}
                        ),
                    }
                )
                total_tokens += chunk.token_count
            return rows, total_tokens
        except TerminalChunkingError, RetryableChunkingError:
            raise
        except MemoryError as exc:
            raise RetryableChunkingError(CHUNKING_MEMORY, str(exc)) from exc

    async def active_chunk_set(
        self,
        content_extraction_id: uuid.UUID,
    ) -> ContentChunkSet | None:
        return await self.chunk_sets.get_active_for_extraction(content_extraction_id)
