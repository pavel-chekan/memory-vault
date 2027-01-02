"""Rebuild/backfill CLI: enqueue embeddings for chunk sets missing embeddings."""

import argparse
import asyncio
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from memory_vault.config import Settings, get_settings
from memory_vault.content.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingSpec,
)
from memory_vault.database import create_database_url
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.services.content_embedding import (
    CONTENT_CHUNK_SET_AGGREGATE_TYPE,
    EMBEDDING_REQUESTED_EVENT_TYPE,
    build_embedding_requested_payload,
)
from memory_vault.services.embedding_provider import resolve_embedding_spec

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 100
EXIT_OK = 0
EXIT_DB_FAILURE = 1
EXIT_CONFIG_ERROR = 2


@dataclass(frozen=True, slots=True)
class RebuildReport:
    scanned: int = 0
    enqueued: int = 0
    skipped_existing: int = 0
    skipped_pending: int = 0


async def enqueue_missing_embedding_requests(
    session_factory: async_sessionmaker[AsyncSession],
    spec: EmbeddingSpec,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> RebuildReport:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    scanned = 0
    enqueued = 0
    skipped_existing = 0
    skipped_pending = 0
    last_id: uuid.UUID | None = None

    while True:
        completed_exists = (
            select(ChunkEmbeddingSet.id)
            .where(
                ChunkEmbeddingSet.chunk_set_id == ContentChunkSet.id,
                ChunkEmbeddingSet.spec_hash == spec.spec_hash,
                ChunkEmbeddingSet.completed_at.is_not(None),
            )
            .exists()
        )
        stmt = select(ContentChunkSet.id).where(~completed_exists)
        if last_id is not None:
            stmt = stmt.where(ContentChunkSet.id > last_id)
        stmt = stmt.order_by(ContentChunkSet.id).limit(batch_size)

        async with session_factory() as session:
            async with session.begin():
                batch = list((await session.scalars(stmt)).all())
        if not batch:
            break
        last_id = batch[-1]

        for chunk_set_id in batch:
            scanned += 1
            async with session_factory(expire_on_commit=False) as session:
                async with session.begin():
                    chunk_set = await session.scalar(
                        select(ContentChunkSet)
                        .where(ContentChunkSet.id == chunk_set_id)
                        .with_for_update()
                    )
                    if chunk_set is None:
                        continue
                    completed = await session.scalar(
                        select(ChunkEmbeddingSet.id)
                        .where(
                            ChunkEmbeddingSet.chunk_set_id == chunk_set.id,
                            ChunkEmbeddingSet.spec_hash == spec.spec_hash,
                            ChunkEmbeddingSet.completed_at.is_not(None),
                        )
                        .limit(1)
                    )
                    if completed is not None:
                        skipped_existing += 1
                        continue
                    pending_event = await session.scalar(
                        select(OutboxEvent.id)
                        .where(
                            OutboxEvent.event_type == EMBEDDING_REQUESTED_EVENT_TYPE,
                            OutboxEvent.aggregate_id == chunk_set.id,
                            OutboxEvent.status.in_(
                                (OutboxEventStatus.PENDING, OutboxEventStatus.PROCESSING)
                            ),
                            OutboxEvent.payload["spec_hash"].astext == spec.spec_hash,
                        )
                        .limit(1)
                    )
                    if pending_event is not None:
                        skipped_pending += 1
                        continue
                    await OutboxRepository(session).create(
                        event_type=EMBEDDING_REQUESTED_EVENT_TYPE,
                        aggregate_type=CONTENT_CHUNK_SET_AGGREGATE_TYPE,
                        aggregate_id=chunk_set.id,
                        payload=build_embedding_requested_payload(
                            chunk_set_id=chunk_set.id,
                            content_extraction_id=chunk_set.content_extraction_id,
                            knowledge_item_id=chunk_set.knowledge_item_id,
                            chunk_count=chunk_set.chunk_count,
                            spec=spec,
                        ),
                    )
                    enqueued += 1

        if len(batch) < batch_size:
            break

    return RebuildReport(
        scanned=scanned,
        enqueued=enqueued,
        skipped_existing=skipped_existing,
        skipped_pending=skipped_pending,
    )


async def _run_cli(spec: EmbeddingSpec, batch_size: int) -> RebuildReport:
    settings = get_settings()
    engine = create_async_engine(
        create_database_url(settings),
        pool_pre_ping=True,
    )
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    try:
        return await enqueue_missing_embedding_requests(
            session_factory,
            spec,
            batch_size=batch_size,
        )
    finally:
        await engine.dispose()


def _load_settings() -> Settings:
    try:
        return get_settings()
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        raise EmbeddingConfigurationError(f"invalid embedding configuration: {details}") from exc


def _parser() -> argparse.ArgumentParser:
    default_spec = resolve_embedding_spec(_load_settings())
    parser = argparse.ArgumentParser(
        description="Enqueue embedding.requested events for chunk sets missing embeddings.",
    )
    parser.add_argument("--provider", default=default_spec.provider)
    parser.add_argument("--model", default=default_spec.model)
    parser.add_argument("--dimensions", type=int, default=default_spec.dimensions)
    parser.add_argument("--model-revision", default=default_spec.model_revision)
    parser.add_argument("--model-quantization", default=default_spec.model_quantization)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    try:
        args = _parser().parse_args(argv)
    except EmbeddingConfigurationError as exc:
        logger.error("Invalid embedding configuration: %s", exc)
        return EXIT_CONFIG_ERROR
    if args.batch_size <= 0:
        logger.error("--batch-size must be greater than zero")
        return EXIT_CONFIG_ERROR
    try:
        spec = resolve_embedding_spec(
            _load_settings(),
            provider=args.provider,
            model=args.model,
            dimensions=args.dimensions,
            model_revision=args.model_revision,
            model_quantization=args.model_quantization,
        )
    except EmbeddingConfigurationError as exc:
        logger.error("Invalid embedding configuration: %s", exc)
        return EXIT_CONFIG_ERROR
    try:
        report = asyncio.run(_run_cli(spec, args.batch_size))
    except Exception:
        logger.exception("Embedding rebuild failed")
        return EXIT_DB_FAILURE
    logger.info("Embedding rebuild report: %s", report)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
