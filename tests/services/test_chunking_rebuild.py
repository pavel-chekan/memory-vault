import asyncio
import hashlib
import logging
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content.chunking import CURRENT_CHUNKING_SPEC, ChunkingSpec
from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.user import User
from memory_vault.repositories.content_chunks import ContentChunkSetRepository
from memory_vault.services import chunking_rebuild as rebuild_module
from memory_vault.services.chunking_rebuild import (
    EXIT_CONFIG_ERROR,
    EXIT_DB_FAILURE,
    EXIT_OK,
    RebuildReport,
    enqueue_missing_chunking_requests,
)
from memory_vault.services.content_chunking import (
    CHUNKING_REQUESTED_EVENT_TYPE,
    CONTENT_EXTRACTION_AGGREGATE_TYPE,
    build_chunking_requested_payload,
)

SessionFactory = async_sessionmaker[AsyncSession]


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def _create_extraction(
    session_factory: SessionFactory,
    *,
    status: ExtractionStatus = ExtractionStatus.SUCCESS,
    content: str = "alpha beta gamma delta",
) -> tuple[ContentExtraction, KnowledgeItem, uuid.UUID]:
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Rebuild")
        session.add(user)
        await session.flush()
        item = KnowledgeItem(
            user_id=user.id,
            source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
            source_id=uuid.uuid4(),
            content="source content",
            content_hash=_hash("source content"),
        )
        session.add(item)
        await session.flush()
        if status is ExtractionStatus.SUCCESS:
            extraction = ContentExtraction(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
                status=status,
                content=content,
                content_hash=_hash(content),
                extraction_metadata={},
            )
        elif status is ExtractionStatus.EMPTY:
            extraction = ContentExtraction(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
                status=status,
                extraction_metadata={},
                empty_reason="EMPTY_TEXT",
            )
        else:
            extraction = ContentExtraction(
                knowledge_item_id=item.id,
                extractor_type=ExtractorType.TEXT,
                extractor_version=1,
                status=status,
                extraction_metadata={},
                error_code="FAILED",
            )
        session.add(extraction)
        await session.commit()
        await session.refresh(user)
        await session.refresh(item)
        await session.refresh(extraction)
    return extraction, item, user.id


async def _create_chunk_set(
    session_factory: SessionFactory,
    extraction: ContentExtraction,
    item: KnowledgeItem,
    spec: ChunkingSpec,
) -> ContentChunkSet:
    async with session_factory() as session:
        chunk_set = await ContentChunkSetRepository(session).create_if_absent(
            content_extraction_id=extraction.id,
            knowledge_item_id=item.id,
            strategy_name=spec.strategy_name,
            strategy_version=spec.strategy_version,
            tokenizer_name=spec.tokenizer_name,
            tokenizer_version=spec.tokenizer_version,
            target_tokens=spec.config.target_tokens,
            max_tokens=spec.config.max_tokens,
            overlap_tokens=spec.config.overlap_tokens,
            config_hash=spec.config_hash,
            chunk_count=1,
            total_tokens=1,
            source_content_hash=extraction.content_hash or _hash(""),
            source_title=None,
            source_metadata={},
        )
        await session.commit()
        assert chunk_set is not None
        await session.refresh(chunk_set)
    return chunk_set


async def _create_event(
    session_factory: SessionFactory,
    extraction: ContentExtraction,
    *,
    spec: ChunkingSpec = CURRENT_CHUNKING_SPEC,
    status: OutboxEventStatus = OutboxEventStatus.PENDING,
) -> OutboxEvent:
    values: dict[str, Any] = {
        "event_type": CHUNKING_REQUESTED_EVENT_TYPE,
        "aggregate_type": CONTENT_EXTRACTION_AGGREGATE_TYPE,
        "aggregate_id": extraction.id,
        "payload": build_chunking_requested_payload(
            content_extraction_id=extraction.id,
            knowledge_item_id=extraction.knowledge_item_id,
            spec=spec,
        ),
        "status": status,
    }
    if status is OutboxEventStatus.PROCESSING:
        values.update(
            locked_by="worker",
            lease_token=uuid.uuid4(),
            lease_expires_at=datetime.now(UTC) + timedelta(minutes=5),
        )
    elif status is OutboxEventStatus.PROCESSED:
        values.update(processed_at=datetime.now(UTC))
    event = OutboxEvent(**values)
    async with session_factory() as session:
        session.add(event)
        await session.commit()
        await session.refresh(event)
    return event


async def _cleanup(session_factory: Any, *, user_ids: list[uuid.UUID]) -> None:
    if not user_ids:
        return
    async with session_factory() as session:
        item_ids = list(
            (
                await session.scalars(
                    select(KnowledgeItem.id).where(KnowledgeItem.user_id.in_(user_ids))
                )
            ).all()
        )
        aggregate_ids: list[uuid.UUID] = list(item_ids)
        if item_ids:
            extraction_ids = list(
                (
                    await session.scalars(
                        select(ContentExtraction.id).where(
                            ContentExtraction.knowledge_item_id.in_(item_ids)
                        )
                    )
                ).all()
            )
            chunk_set_ids = list(
                (
                    await session.scalars(
                        select(ContentChunkSet.id).where(
                            ContentChunkSet.knowledge_item_id.in_(item_ids)
                        )
                    )
                ).all()
            )
            aggregate_ids.extend(extraction_ids)
            aggregate_ids.extend(chunk_set_ids)
        if aggregate_ids:
            await session.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
            )
        await session.execute(delete(User).where(User.id.in_(user_ids)))
        await session.commit()


async def _events_for_extraction(
    session_factory: SessionFactory,
    extraction_id: uuid.UUID,
) -> list[OutboxEvent]:
    async with session_factory() as session:
        rows = await session.scalars(
            select(OutboxEvent).where(
                OutboxEvent.event_type == CHUNKING_REQUESTED_EVENT_TYPE,
                OutboxEvent.aggregate_id == extraction_id,
            )
        )
        return list(rows.all())


@pytest.fixture
def rebuild_factory(engine: AsyncEngine) -> SessionFactory:
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


async def test_enqueues_missing_only_and_reports_counters(
    rebuild_factory: SessionFactory,
) -> None:
    missing_extraction, _missing_item, missing_user = await _create_extraction(rebuild_factory)
    pending_extraction, _pending_item, pending_user = await _create_extraction(rebuild_factory)
    await _create_event(rebuild_factory, pending_extraction, status=OutboxEventStatus.PENDING)
    processing_extraction, _proc_item, proc_user = await _create_extraction(rebuild_factory)
    await _create_event(
        rebuild_factory,
        processing_extraction,
        status=OutboxEventStatus.PROCESSING,
    )
    failed_event_extraction, _failed_ev_item, failed_ev_user = await _create_extraction(
        rebuild_factory
    )
    await _create_event(rebuild_factory, failed_event_extraction, status=OutboxEventStatus.FAILED)
    built_extraction, built_item, built_user = await _create_extraction(rebuild_factory)
    await _create_chunk_set(rebuild_factory, built_extraction, built_item, CURRENT_CHUNKING_SPEC)
    empty_extraction, _empty_item, empty_user = await _create_extraction(
        rebuild_factory,
        status=ExtractionStatus.EMPTY,
    )
    failed_extraction, _failed_item, failed_user = await _create_extraction(
        rebuild_factory,
        status=ExtractionStatus.FAILED,
    )
    user_ids = [
        missing_user,
        pending_user,
        proc_user,
        failed_ev_user,
        built_user,
        empty_user,
        failed_user,
    ]
    try:
        report = await enqueue_missing_chunking_requests(
            rebuild_factory,
            CURRENT_CHUNKING_SPEC,
            batch_size=10,
        )

        assert report.scanned == 4
        assert report.enqueued == 2
        assert report.skipped_pending == 2
        assert report.skipped_existing == 0

        missing_events = await _events_for_extraction(rebuild_factory, missing_extraction.id)
        assert len(missing_events) == 1
        assert missing_events[0].aggregate_type == CONTENT_EXTRACTION_AGGREGATE_TYPE
        assert missing_events[0].payload == build_chunking_requested_payload(
            content_extraction_id=missing_extraction.id,
            knowledge_item_id=missing_extraction.knowledge_item_id,
        )
        failed_event_events = await _events_for_extraction(
            rebuild_factory,
            failed_event_extraction.id,
        )
        assert len(failed_event_events) == 2
        for extraction in (built_extraction, empty_extraction, failed_extraction):
            events = await _events_for_extraction(rebuild_factory, extraction.id)
            assert events == []
        assert len(await _events_for_extraction(rebuild_factory, pending_extraction.id)) == 1
        assert len(await _events_for_extraction(rebuild_factory, processing_extraction.id)) == 1
    finally:
        await _cleanup(rebuild_factory, user_ids=user_ids)


async def test_idempotent_second_run_skips_pending(
    rebuild_factory: SessionFactory,
) -> None:
    extraction, _item, user_id = await _create_extraction(rebuild_factory)
    try:
        first = await enqueue_missing_chunking_requests(rebuild_factory, CURRENT_CHUNKING_SPEC)
        second = await enqueue_missing_chunking_requests(rebuild_factory, CURRENT_CHUNKING_SPEC)

        assert first == RebuildReport(
            scanned=1,
            enqueued=1,
            skipped_existing=0,
            skipped_pending=0,
        )
        assert second == RebuildReport(
            scanned=1,
            enqueued=0,
            skipped_existing=0,
            skipped_pending=1,
        )
        assert len(await _events_for_extraction(rebuild_factory, extraction.id)) == 1
    finally:
        await _cleanup(rebuild_factory, user_ids=[user_id])


async def test_keyset_pagination_enqueues_all_missing(
    rebuild_factory: SessionFactory,
) -> None:
    created = [await _create_extraction(rebuild_factory) for _ in range(3)]
    user_ids = [user_id for _extraction, _item, user_id in created]
    try:
        report = await enqueue_missing_chunking_requests(
            rebuild_factory,
            CURRENT_CHUNKING_SPEC,
            batch_size=1,
        )

        assert report.scanned == 3
        assert report.enqueued == 3
        for extraction, _item, _user_id in created:
            assert len(await _events_for_extraction(rebuild_factory, extraction.id)) == 1
    finally:
        await _cleanup(rebuild_factory, user_ids=user_ids)


async def test_concurrent_runs_enqueue_once(
    rebuild_factory: SessionFactory,
) -> None:
    extraction, _item, user_id = await _create_extraction(rebuild_factory)
    barrier = asyncio.Barrier(2)

    async def run() -> RebuildReport:
        await barrier.wait()
        return await enqueue_missing_chunking_requests(
            rebuild_factory,
            CURRENT_CHUNKING_SPEC,
        )

    try:
        reports = await asyncio.gather(run(), run())

        assert sum(report.enqueued for report in reports) == 1
        assert len(await _events_for_extraction(rebuild_factory, extraction.id)) == 1
    finally:
        await _cleanup(rebuild_factory, user_ids=[user_id])


def test_cli_unknown_spec_returns_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    async def fake_run(spec: ChunkingSpec, batch_size: int) -> RebuildReport:
        nonlocal called
        called = True
        return RebuildReport()

    monkeypatch.setattr(rebuild_module, "_run_cli", fake_run)

    assert (
        rebuild_module.main(["--strategy-name", "unknown", "--strategy-version", "1"])
        == EXIT_CONFIG_ERROR
    )
    assert (
        rebuild_module.main(["--strategy-name", "recursive", "--strategy-version", "99"])
        == EXIT_CONFIG_ERROR
    )
    assert rebuild_module.main(["--batch-size", "0"]) == EXIT_CONFIG_ERROR
    assert called is False


def test_cli_success_and_db_failure_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    report = RebuildReport(scanned=1, enqueued=1)
    captured: list[tuple[ChunkingSpec, int]] = []

    async def fake_run(spec: ChunkingSpec, batch_size: int) -> RebuildReport:
        captured.append((spec, batch_size))
        return report

    monkeypatch.setattr(rebuild_module, "_run_cli", fake_run)
    with caplog.at_level(logging.INFO, logger=rebuild_module.__name__):
        code = rebuild_module.main(["--batch-size", "7"])

    assert code == EXIT_OK
    assert captured == [(CURRENT_CHUNKING_SPEC, 7)]
    assert any("Chunking rebuild report" in record.getMessage() for record in caplog.records)

    async def failing_run(spec: ChunkingSpec, batch_size: int) -> RebuildReport:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(rebuild_module, "_run_cli", failing_run)
    with caplog.at_level(logging.ERROR, logger=rebuild_module.__name__):
        code = rebuild_module.main([])
    assert code == EXIT_DB_FAILURE


def test_parser_defaults_follow_current_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = rebuild_module._parser().parse_args([])
    assert args.strategy_name == CURRENT_CHUNKING_SPEC.strategy_name
    assert args.strategy_version == CURRENT_CHUNKING_SPEC.strategy_version
    assert args.batch_size == rebuild_module.DEFAULT_BATCH_SIZE

    fake = SimpleNamespace(strategy_name="future", strategy_version=7)
    monkeypatch.setattr(rebuild_module, "CURRENT_CHUNKING_SPEC", fake)
    args_after = rebuild_module._parser().parse_args([])
    assert args_after.strategy_name == "future"
    assert args_after.strategy_version == 7
