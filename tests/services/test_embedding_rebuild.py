import asyncio
import hashlib
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.config import Settings
from memory_vault.content.embeddings import DEFAULT_EMBEDDING_SPEC, EmbeddingSpec
from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.user import User
from memory_vault.services import embedding_rebuild as rebuild_module
from memory_vault.services.content_embedding import (
    CONTENT_CHUNK_SET_AGGREGATE_TYPE,
    EMBEDDING_REQUESTED_EVENT_TYPE,
    build_embedding_requested_payload,
)
from memory_vault.services.embedding_rebuild import (
    EXIT_CONFIG_ERROR,
    EXIT_DB_FAILURE,
    EXIT_OK,
    RebuildReport,
    enqueue_missing_embedding_requests,
)

SessionFactory = async_sessionmaker[AsyncSession]
SPEC = EmbeddingSpec(provider="test", model="model-a", dimensions=3)


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "postgres_password": SecretStr("secret"),
        "telegram_bot_token": SecretStr("token"),
        "storage_access_key": SecretStr("access-key"),
        "storage_secret_key": SecretStr("secret-key"),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


async def _create_chunk_set(
    session_factory: SessionFactory,
) -> tuple[ContentChunkSet, uuid.UUID]:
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
        extraction = ContentExtraction(
            knowledge_item_id=item.id,
            extractor_type=ExtractorType.TEXT,
            extractor_version=1,
            status=ExtractionStatus.SUCCESS,
            content="extracted content",
            content_hash=_hash("extracted content"),
            extraction_metadata={},
        )
        session.add(extraction)
        await session.flush()
        chunk_set = ContentChunkSet(
            content_extraction_id=extraction.id,
            knowledge_item_id=item.id,
            strategy_name="recursive",
            strategy_version=1,
            tokenizer_name="whitespace",
            tokenizer_version=1,
            target_tokens=400,
            max_tokens=600,
            overlap_tokens=50,
            config_hash="c" * 64,
            chunk_count=1,
            total_tokens=1,
            source_content_hash=extraction.content_hash or _hash(""),
            source_title=None,
            source_metadata={},
        )
        session.add(chunk_set)
        await session.commit()
        await session.refresh(chunk_set)
    return chunk_set, user.id


async def _create_embedding_set(
    session_factory: SessionFactory,
    chunk_set: ContentChunkSet,
    *,
    spec: EmbeddingSpec = SPEC,
    completed: bool = True,
) -> ChunkEmbeddingSet:
    async with session_factory() as session:
        embedding_set = ChunkEmbeddingSet(
            chunk_set_id=chunk_set.id,
            provider=spec.provider,
            model=spec.canonical_model,
            dimensions=spec.dimensions,
            spec_hash=spec.spec_hash,
            completed_at=datetime.now(UTC) if completed else None,
        )
        session.add(embedding_set)
        await session.commit()
        await session.refresh(embedding_set)
    return embedding_set


async def _create_event(
    session_factory: SessionFactory,
    chunk_set: ContentChunkSet,
    *,
    spec: EmbeddingSpec = SPEC,
    status: OutboxEventStatus = OutboxEventStatus.PENDING,
) -> OutboxEvent:
    values: dict[str, Any] = {
        "event_type": EMBEDDING_REQUESTED_EVENT_TYPE,
        "aggregate_type": CONTENT_CHUNK_SET_AGGREGATE_TYPE,
        "aggregate_id": chunk_set.id,
        "payload": build_embedding_requested_payload(
            chunk_set_id=chunk_set.id,
            content_extraction_id=chunk_set.content_extraction_id,
            knowledge_item_id=chunk_set.knowledge_item_id,
            chunk_count=chunk_set.chunk_count,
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


async def _cleanup(session_factory: SessionFactory, *, user_ids: list[uuid.UUID]) -> None:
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
        await session.execute(
            delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
        )
        await session.execute(delete(User).where(User.id.in_(user_ids)))
        await session.commit()


async def _events_for_chunk_set(
    session_factory: SessionFactory,
    chunk_set_id: uuid.UUID,
) -> list[OutboxEvent]:
    async with session_factory() as session:
        rows = await session.scalars(
            select(OutboxEvent).where(
                OutboxEvent.event_type == EMBEDDING_REQUESTED_EVENT_TYPE,
                OutboxEvent.aggregate_id == chunk_set_id,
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


async def test_enqueues_missing_and_incomplete_and_reports_counters(
    rebuild_factory: SessionFactory,
) -> None:
    missing_set, missing_user = await _create_chunk_set(rebuild_factory)
    incomplete_set, incomplete_user = await _create_chunk_set(rebuild_factory)
    await _create_embedding_set(rebuild_factory, incomplete_set, completed=False)
    pending_set, pending_user = await _create_chunk_set(rebuild_factory)
    await _create_event(rebuild_factory, pending_set, status=OutboxEventStatus.PENDING)
    processing_set, proc_user = await _create_chunk_set(rebuild_factory)
    await _create_event(rebuild_factory, processing_set, status=OutboxEventStatus.PROCESSING)
    failed_event_set, failed_ev_user = await _create_chunk_set(rebuild_factory)
    await _create_event(rebuild_factory, failed_event_set, status=OutboxEventStatus.FAILED)
    completed_set, completed_user = await _create_chunk_set(rebuild_factory)
    await _create_embedding_set(rebuild_factory, completed_set, completed=True)
    other_spec_pending_set, other_spec_user = await _create_chunk_set(rebuild_factory)
    other_spec = EmbeddingSpec(provider="test", model="model-b", dimensions=3)
    await _create_event(
        rebuild_factory,
        other_spec_pending_set,
        spec=other_spec,
        status=OutboxEventStatus.PENDING,
    )
    user_ids = [
        missing_user,
        incomplete_user,
        pending_user,
        proc_user,
        failed_ev_user,
        completed_user,
        other_spec_user,
    ]
    try:
        report = await enqueue_missing_embedding_requests(
            rebuild_factory,
            SPEC,
            batch_size=10,
        )

        assert report == RebuildReport(
            scanned=6,
            enqueued=4,
            skipped_existing=0,
            skipped_pending=2,
        )
        missing_events = await _events_for_chunk_set(rebuild_factory, missing_set.id)
        assert len(missing_events) == 1
        assert missing_events[0].aggregate_type == CONTENT_CHUNK_SET_AGGREGATE_TYPE
        assert missing_events[0].payload == build_embedding_requested_payload(
            chunk_set_id=missing_set.id,
            content_extraction_id=missing_set.content_extraction_id,
            knowledge_item_id=missing_set.knowledge_item_id,
            chunk_count=missing_set.chunk_count,
            spec=SPEC,
        )
        assert len(await _events_for_chunk_set(rebuild_factory, incomplete_set.id)) == 1
        assert len(await _events_for_chunk_set(rebuild_factory, pending_set.id)) == 1
        assert len(await _events_for_chunk_set(rebuild_factory, processing_set.id)) == 1
        assert len(await _events_for_chunk_set(rebuild_factory, failed_event_set.id)) == 2
        assert await _events_for_chunk_set(rebuild_factory, completed_set.id) == []
        assert len(await _events_for_chunk_set(rebuild_factory, other_spec_pending_set.id)) == 2
    finally:
        await _cleanup(rebuild_factory, user_ids=user_ids)


async def test_completed_sets_are_not_scanned(rebuild_factory: SessionFactory) -> None:
    completed_set, user_id = await _create_chunk_set(rebuild_factory)
    await _create_embedding_set(rebuild_factory, completed_set, completed=True)
    try:
        report = await enqueue_missing_embedding_requests(rebuild_factory, SPEC)
        assert report == RebuildReport(
            scanned=0,
            enqueued=0,
            skipped_existing=0,
            skipped_pending=0,
        )
    finally:
        await _cleanup(rebuild_factory, user_ids=[user_id])


async def test_idempotent_second_run_skips_pending(rebuild_factory: SessionFactory) -> None:
    chunk_set, user_id = await _create_chunk_set(rebuild_factory)
    try:
        first = await enqueue_missing_embedding_requests(rebuild_factory, SPEC)
        second = await enqueue_missing_embedding_requests(rebuild_factory, SPEC)
        assert first == RebuildReport(scanned=1, enqueued=1)
        assert second == RebuildReport(scanned=1, enqueued=0, skipped_pending=1)
        assert len(await _events_for_chunk_set(rebuild_factory, chunk_set.id)) == 1
    finally:
        await _cleanup(rebuild_factory, user_ids=[user_id])


async def test_keyset_pagination_enqueues_all_missing(
    rebuild_factory: SessionFactory,
) -> None:
    created = [await _create_chunk_set(rebuild_factory) for _ in range(3)]
    user_ids = [user_id for _chunk_set, user_id in created]
    try:
        report = await enqueue_missing_embedding_requests(
            rebuild_factory,
            SPEC,
            batch_size=1,
        )
        assert report.scanned == 3
        assert report.enqueued == 3
        for chunk_set, _user_id in created:
            assert len(await _events_for_chunk_set(rebuild_factory, chunk_set.id)) == 1
    finally:
        await _cleanup(rebuild_factory, user_ids=user_ids)


async def test_concurrent_runs_enqueue_once(rebuild_factory: SessionFactory) -> None:
    chunk_set, user_id = await _create_chunk_set(rebuild_factory)
    barrier = asyncio.Barrier(2)

    async def run() -> RebuildReport:
        await barrier.wait()
        return await enqueue_missing_embedding_requests(rebuild_factory, SPEC)

    try:
        reports = await asyncio.gather(run(), run())
        assert sum(report.enqueued for report in reports) == 1
        assert sum(report.skipped_pending for report in reports) == 1
        assert len(await _events_for_chunk_set(rebuild_factory, chunk_set.id)) == 1
    finally:
        await _cleanup(rebuild_factory, user_ids=[user_id])


def test_parser_defaults_follow_settings_spec_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        rebuild_module,
        "get_settings",
        lambda: _settings(),
    )
    args = rebuild_module._parser().parse_args([])
    assert args.provider == DEFAULT_EMBEDDING_SPEC.provider
    assert args.model == DEFAULT_EMBEDDING_SPEC.model
    assert args.dimensions == DEFAULT_EMBEDDING_SPEC.dimensions
    assert args.model_revision is None
    assert args.model_quantization is None
    assert args.batch_size == rebuild_module.DEFAULT_BATCH_SIZE

    openai_settings = _settings(
        embedding_provider="openai_compatible",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_dimensions=1024,
        embedding_model_revision="rev1",
        embedding_model_quantization="f16",
    )
    monkeypatch.setattr(rebuild_module, "get_settings", lambda: openai_settings)
    args_after = rebuild_module._parser().parse_args([])
    assert args_after.provider == "openai_compatible"
    assert args_after.model == "Qwen/Qwen3-Embedding-0.6B"
    assert args_after.dimensions == 1024
    assert args_after.model_revision == "rev1"
    assert args_after.model_quantization == "f16"


def test_cli_invalid_config_returns_config_error_before_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rebuild_module, "get_settings", lambda: _settings())
    called = False

    async def fake_run(spec: EmbeddingSpec, batch_size: int) -> RebuildReport:
        nonlocal called
        called = True
        return RebuildReport()

    monkeypatch.setattr(rebuild_module, "_run_cli", fake_run)

    assert rebuild_module.main(["--provider", "unknown"]) == EXIT_CONFIG_ERROR
    assert rebuild_module.main(["--dimensions", "0"]) == EXIT_CONFIG_ERROR
    assert rebuild_module.main(["--batch-size", "0"]) == EXIT_CONFIG_ERROR
    assert called is False


def test_cli_success_and_db_failure_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(rebuild_module, "get_settings", lambda: _settings())
    report = RebuildReport(scanned=1, enqueued=1)
    captured: list[tuple[EmbeddingSpec, int]] = []

    async def fake_run(spec: EmbeddingSpec, batch_size: int) -> RebuildReport:
        captured.append((spec, batch_size))
        return report

    monkeypatch.setattr(rebuild_module, "_run_cli", fake_run)
    with caplog.at_level(logging.INFO, logger=rebuild_module.__name__):
        code = rebuild_module.main(["--batch-size", "7"])
    assert code == EXIT_OK
    assert captured == [(DEFAULT_EMBEDDING_SPEC, 7)]
    assert any("Embedding rebuild report" in record.getMessage() for record in caplog.records)

    async def failing_run(spec: EmbeddingSpec, batch_size: int) -> RebuildReport:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(rebuild_module, "_run_cli", failing_run)
    with caplog.at_level(logging.ERROR, logger=rebuild_module.__name__):
        code = rebuild_module.main([])
    assert code == EXIT_DB_FAILURE


def test_cli_parser_error_when_settings_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        rebuild_module,
        "get_settings",
        lambda: _settings(
            embedding_provider="openai_compatible",
            embedding_model="m",
            embedding_dimensions=8,
            embedding_query_instruction="none",
        ),
    )
    # openai settings are valid; unknown provider is not.
    assert rebuild_module._parser().parse_args([]).provider == "openai_compatible"
    monkeypatch.setattr(
        rebuild_module,
        "get_settings",
        lambda: _settings(embedding_provider="bogus"),
    )
    assert rebuild_module.main([]) == EXIT_CONFIG_ERROR


def test_cli_malformed_settings_env_returns_config_error_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "secret")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "token")
    monkeypatch.setenv("STORAGE_ACCESS_KEY", "access")
    monkeypatch.setenv("STORAGE_SECRET_KEY", "secret-key")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "0")
    monkeypatch.setattr(rebuild_module, "get_settings", lambda: Settings(_env_file=None))
    called = False

    async def fake_run(spec: EmbeddingSpec, batch_size: int) -> RebuildReport:
        nonlocal called
        called = True
        return RebuildReport()

    monkeypatch.setattr(rebuild_module, "_run_cli", fake_run)
    with caplog.at_level(logging.ERROR, logger=rebuild_module.__name__):
        code = rebuild_module.main([])

    assert code == EXIT_CONFIG_ERROR
    assert called is False
    assert any(
        "Invalid embedding configuration" in record.getMessage() for record in caplog.records
    )
    assert "Traceback" not in caplog.text
