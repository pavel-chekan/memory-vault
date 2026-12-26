"""Orphan/stale source-file cleanup CLI.

Two passes run in order:

- Pass A abandons stale ``PENDING`` rows whose ``source_file.received`` outbox
  event is ``FAILED`` or missing (and which have no ``PENDING``/``PROCESSING``
  event). Each row is locked (``FOR UPDATE``), re-checked together with its
  outbox events in one short transaction, and marked ``FAILED`` with
  ``PROCESSING_ABANDONED``. The object is deleted best-effort outside any
  transaction only after the row is ``FAILED``.
- Pass B lists objects under the prefix and deletes keys that belong to no
  ``SourceFile`` row or to a ``FAILED`` row. Objects belonging to ``PENDING``
  rows are never deleted here (stale ``PENDING`` rows are owned by Pass A's
  event-aware, locked reconciliation; once a row becomes ``FAILED`` a later
  pass deletes its object). Objects belonging to ``STORED`` rows are never
  deleted. The row lookup uses ``SELECT ... FOR UPDATE`` so a concurrent
  ``PENDING`` -> ``STORED`` finalize cannot be observed from a stale read.
  Malformed keys under the prefix are counted and logged, never deleted.

The CLI does not create or ensure the bucket: a missing/forbidden bucket is
reported as a storage configuration error with a non-zero exit code. Exit
codes: ``0`` success, ``1`` delete failures, ``2`` storage/configuration error.

Run with ``python -m memory_vault.storage.cleanup``.
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from memory_vault.config import get_settings
from memory_vault.database import create_database_url
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.repositories.source_files import SourceFileRepository
from memory_vault.services.source_files import SOURCE_FILE_RECEIVED_EVENT_TYPE
from memory_vault.storage.errors import StorageConfigurationError, StorageError
from memory_vault.storage.protocol import ObjectStorage
from memory_vault.workers.source_file_received import PROCESSING_ABANDONED

logger = logging.getLogger(__name__)

DEFAULT_GRACE_PERIOD = timedelta(hours=24)
DEFAULT_PREFIX = "source-files/"

EXIT_OK = 0
EXIT_DELETE_FAILURES = 1
EXIT_STORAGE_ERROR = 2


@dataclass(frozen=True, slots=True)
class CleanupReport:
    abandoned_pending: int = 0
    deleted_abandoned_objects: int = 0
    deleted_orphans: int = 0
    failed_deletes: int = 0
    skipped_malformed_keys: int = 0


def parse_source_file_key(key: str) -> tuple[uuid.UUID, uuid.UUID] | None:
    """Parse ``source-files/{user_id}/{file_id}/original``; invalid returns None."""
    parts = key.split("/")
    if len(parts) != 4 or parts[0] != "source-files" or parts[3] != "original":
        return None
    try:
        return uuid.UUID(parts[1]), uuid.UUID(parts[2])
    except ValueError:
        return None


async def _abandon_candidates(
    session_factory: async_sessionmaker[AsyncSession],
    storage: ObjectStorage,
    cutoff: datetime,
) -> tuple[int, int, int]:
    async with session_factory(expire_on_commit=False) as session:
        async with session.begin():
            stale = await SourceFileRepository(session).list_stale_pending(cutoff)
            candidates = [(row.id, row.storage_key) for row in stale]

    abandoned = 0
    deleted = 0
    failures = 0

    for source_file_id, storage_key in candidates:
        eligible = False
        async with session_factory(expire_on_commit=False) as session:
            async with session.begin():
                repo = SourceFileRepository(session)
                # Lock the row first: this serializes with finalize_stored,
                # which locks the same row and transitions PENDING -> STORED.
                row = await repo.get_for_update(source_file_id)
                if (
                    row is not None
                    and row.status is SourceFileStatus.PENDING
                    and row.updated_at < cutoff
                ):
                    statuses = set(
                        (
                            await session.scalars(
                                select(OutboxEvent.status).where(
                                    OutboxEvent.event_type == SOURCE_FILE_RECEIVED_EVENT_TYPE,
                                    OutboxEvent.aggregate_id == source_file_id,
                                )
                            )
                        ).all()
                    )
                    active_event = (
                        OutboxEventStatus.PENDING in statuses
                        or OutboxEventStatus.PROCESSING in statuses
                    )
                    only_failed_or_missing = not statuses or statuses == {OutboxEventStatus.FAILED}
                    if not active_event and only_failed_or_missing:
                        marked = await repo.mark_failed(
                            source_file_id,
                            error_code=PROCESSING_ABANDONED,
                            error_message="stale PENDING source file abandoned by cleanup",
                        )
                        eligible = marked is not None

        if not eligible:
            continue

        abandoned += 1
        try:
            await storage.delete(storage_key)
            deleted += 1
        except StorageConfigurationError:
            raise
        except Exception as exc:
            logger.warning(
                "Failed to delete abandoned object %s: %s",
                storage_key,
                exc,
            )
            failures += 1

    return abandoned, deleted, failures


async def _sweep_orphans(
    session_factory: async_sessionmaker[AsyncSession],
    storage: ObjectStorage,
    prefix: str,
) -> tuple[int, int, int]:
    deleted = 0
    failures = 0
    skipped_malformed = 0

    async for key in storage.iter_keys(prefix):
        if parse_source_file_key(key) is None:
            skipped_malformed += 1
            logger.warning(
                "Skipping malformed source-file key under prefix %s: %s",
                prefix,
                key,
            )
            continue

        should_delete = False
        async with session_factory(expire_on_commit=False) as session:
            async with session.begin():
                # FOR UPDATE serializes with finalize_stored's locked
                # PENDING -> STORED transition; a PENDING row is never deleted
                # in Pass B regardless of age.
                row = await session.scalar(
                    select(SourceFile).where(SourceFile.storage_key == key).with_for_update()
                )
                if row is None:
                    should_delete = True
                elif row.status is SourceFileStatus.FAILED:
                    # FAILED is terminal (mark_stored only updates PENDING).
                    should_delete = True

        if not should_delete:
            continue

        try:
            await storage.delete(key)
            deleted += 1
        except StorageConfigurationError:
            raise
        except Exception as exc:
            logger.warning("Failed to delete orphan object %s: %s", key, exc)
            failures += 1

    return deleted, failures, skipped_malformed


async def cleanup_orphan_source_files(
    session_factory: async_sessionmaker[AsyncSession],
    storage: ObjectStorage,
    *,
    grace_period: timedelta = DEFAULT_GRACE_PERIOD,
    prefix: str = DEFAULT_PREFIX,
) -> CleanupReport:
    cutoff = datetime.now(UTC) - grace_period

    abandoned, deleted_abandoned, abandoned_failures = await _abandon_candidates(
        session_factory,
        storage,
        cutoff,
    )
    deleted_orphans, orphan_failures, skipped_malformed = await _sweep_orphans(
        session_factory,
        storage,
        prefix,
    )

    return CleanupReport(
        abandoned_pending=abandoned,
        deleted_abandoned_objects=deleted_abandoned,
        deleted_orphans=deleted_orphans,
        failed_deletes=abandoned_failures + orphan_failures,
        skipped_malformed_keys=skipped_malformed,
    )


async def _run_cli() -> CleanupReport:
    # Deferred import: the concrete S3 adapter is instantiated only by the
    # application entrypoint (main.py) and operational entrypoints like this.
    from memory_vault.storage.s3 import create_object_storage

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
        async with create_object_storage(settings) as storage:
            return await cleanup_orphan_source_files(session_factory, storage)
    finally:
        await engine.dispose()


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    try:
        report = asyncio.run(_run_cli())
    except StorageConfigurationError as exc:
        logger.error("Source-file cleanup storage configuration error: %s", exc)
        return EXIT_STORAGE_ERROR
    except StorageError as exc:
        logger.error("Source-file cleanup storage error: %s", exc)
        return EXIT_STORAGE_ERROR

    logger.info("Source-file cleanup report: %s", report)
    if report.failed_deletes > 0:
        logger.error(
            "Source-file cleanup finished with %d delete failures",
            report.failed_deletes,
        )
        return EXIT_DELETE_FAILURES
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
