"""Rebuild/backfill CLI: enqueue chunking for SUCCESS extractions missing a set."""

import argparse
import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from memory_vault.config import get_settings
from memory_vault.content.chunking import (
    CHUNKING_SPECS,
    CURRENT_CHUNKING_SPEC,
    ChunkingSpec,
)
from memory_vault.content.extraction import ExtractionStatus
from memory_vault.database import create_database_url
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.repositories.content_chunks import ContentChunkSetRepository
from memory_vault.repositories.content_extractions import ContentExtractionRepository
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.services.content_chunking import (
    CHUNKING_REQUESTED_EVENT_TYPE,
    CONTENT_EXTRACTION_AGGREGATE_TYPE,
    build_chunking_requested_payload,
)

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


async def enqueue_missing_chunking_requests(
    session_factory: async_sessionmaker[AsyncSession],
    spec: ChunkingSpec,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> RebuildReport:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    scanned = 0
    enqueued = 0
    skipped_existing = 0
    skipped_pending = 0
    last_id = None

    while True:
        exists_set = (
            select(ContentChunkSet.id)
            .where(
                ContentChunkSet.content_extraction_id == ContentExtraction.id,
                ContentChunkSet.config_hash == spec.config_hash,
            )
            .exists()
        )
        stmt = select(ContentExtraction.id, ContentExtraction.knowledge_item_id).where(
            ContentExtraction.status == ExtractionStatus.SUCCESS,
            ContentExtraction.content.is_not(None),
            ~exists_set,
        )
        if last_id is not None:
            stmt = stmt.where(ContentExtraction.id > last_id)
        stmt = stmt.order_by(ContentExtraction.id).limit(batch_size)

        async with session_factory() as session:
            async with session.begin():
                batch = list((await session.execute(stmt)).all())
        if not batch:
            break
        last_id = batch[-1][0]

        for extraction_id, _knowledge_item_id in batch:
            scanned += 1
            async with session_factory(expire_on_commit=False) as session:
                async with session.begin():
                    extraction = await ContentExtractionRepository(session).get_for_update(
                        extraction_id
                    )
                    if (
                        extraction is None
                        or extraction.status is not ExtractionStatus.SUCCESS
                        or extraction.content is None
                    ):
                        continue
                    existing = await ContentChunkSetRepository(session).get_by_identity(
                        extraction_id,
                        spec.config_hash,
                    )
                    if existing is not None:
                        skipped_existing += 1
                        continue
                    pending_event = await session.scalar(
                        select(OutboxEvent.id)
                        .where(
                            OutboxEvent.event_type == CHUNKING_REQUESTED_EVENT_TYPE,
                            OutboxEvent.aggregate_id == extraction_id,
                            OutboxEvent.status.in_(
                                (OutboxEventStatus.PENDING, OutboxEventStatus.PROCESSING)
                            ),
                            OutboxEvent.payload["config_hash"].astext == spec.config_hash,
                        )
                        .limit(1)
                    )
                    if pending_event is not None:
                        skipped_pending += 1
                        continue
                    await OutboxRepository(session).create(
                        event_type=CHUNKING_REQUESTED_EVENT_TYPE,
                        aggregate_type=CONTENT_EXTRACTION_AGGREGATE_TYPE,
                        aggregate_id=extraction_id,
                        payload=build_chunking_requested_payload(
                            content_extraction_id=extraction_id,
                            knowledge_item_id=extraction.knowledge_item_id,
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


async def _run_cli(spec: ChunkingSpec, batch_size: int) -> RebuildReport:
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
        return await enqueue_missing_chunking_requests(
            session_factory,
            spec,
            batch_size=batch_size,
        )
    finally:
        await engine.dispose()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enqueue chunking.requested events for extractions missing a chunk set.",
    )
    parser.add_argument(
        "--strategy-name",
        default=CURRENT_CHUNKING_SPEC.strategy_name,
    )
    parser.add_argument(
        "--strategy-version",
        type=int,
        default=CURRENT_CHUNKING_SPEC.strategy_version,
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = _parser().parse_args(argv)
    if args.batch_size <= 0:
        logger.error("--batch-size must be greater than zero")
        return EXIT_CONFIG_ERROR
    spec = CHUNKING_SPECS.get((args.strategy_name, args.strategy_version))
    if spec is None:
        logger.error(
            "Unsupported chunking spec %s version %s",
            args.strategy_name,
            args.strategy_version,
        )
        return EXIT_CONFIG_ERROR
    try:
        report = asyncio.run(_run_cli(spec, args.batch_size))
    except Exception:
        logger.exception("Chunking rebuild failed")
        return EXIT_DB_FAILURE
    logger.info("Chunking rebuild report: %s", report)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
