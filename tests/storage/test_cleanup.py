import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fakes.storage import FakeObjectStorage
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.models.user import User
from memory_vault.repositories.source_files import SourceFileRepository
from memory_vault.services.source_files import (
    SOURCE_FILE_AGGREGATE_TYPE,
    SOURCE_FILE_RECEIVED_EVENT_TYPE,
    SourceFileService,
)
from memory_vault.storage import cleanup as cleanup_module
from memory_vault.storage.cleanup import (
    CleanupReport,
    cleanup_orphan_source_files,
    parse_source_file_key,
)
from memory_vault.storage.errors import StorageConfigurationError, StorageTransientError
from memory_vault.storage.keys import make_source_file_key
from memory_vault.workers.source_file_received import PROCESSING_ABANDONED

SessionFactory = async_sessionmaker[AsyncSession]

_VALID_SHA256 = "e" * 64
_OBJECT_BYTES = b"%PDF-1.4\ncleanup fixture\n"


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


async def _create_user(session_factory: SessionFactory) -> User:
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Cleanup")
        session.add(user)
        await session.commit()
        await session.refresh(user)
    return user


async def _create_source_file(
    session_factory: SessionFactory,
    user_id: uuid.UUID,
    *,
    status: SourceFileStatus = SourceFileStatus.PENDING,
    updated_at: datetime | None = None,
) -> SourceFile:
    source_file_id = uuid.uuid4()
    values: dict[str, Any] = {
        "id": source_file_id,
        "user_id": user_id,
        "telegram_update_id": _unique_telegram_id(),
        "telegram_chat_id": _unique_telegram_id(),
        "telegram_message_id": _unique_telegram_id(),
        "telegram_file_id": "telegram-file-id",
        "telegram_file_unique_id": uuid.uuid4().hex[:32],
        "original_filename": "doc.pdf",
        "declared_mime_type": "application/pdf",
        "declared_size_bytes": 1024,
        "storage_key": make_source_file_key(user_id, source_file_id),
        "status": status,
    }
    if status is SourceFileStatus.STORED:
        values.update(
            detected_mime_type="application/pdf",
            actual_size_bytes=12,
            sha256=_VALID_SHA256,
        )
    elif status is SourceFileStatus.FAILED:
        values.update(error_code="TEST_FAILURE", error_message="failed earlier")
    if updated_at is not None:
        values["updated_at"] = updated_at

    source_file = SourceFile(**values)
    async with session_factory() as session:
        session.add(source_file)
        await session.commit()
        await session.refresh(source_file)
    return source_file


async def _create_event(
    session_factory: SessionFactory,
    source_file_id: uuid.UUID,
    *,
    status: OutboxEventStatus = OutboxEventStatus.FAILED,
) -> OutboxEvent:
    now = datetime.now(UTC)
    values: dict[str, Any] = {
        "event_type": SOURCE_FILE_RECEIVED_EVENT_TYPE,
        "aggregate_type": SOURCE_FILE_AGGREGATE_TYPE,
        "aggregate_id": source_file_id,
        "payload": {"source_file_id": str(source_file_id)},
        "status": status,
    }
    if status is OutboxEventStatus.PROCESSING:
        values.update(
            locked_by="worker",
            lease_token=uuid.uuid4(),
            lease_expires_at=now + timedelta(minutes=5),
        )
    elif status is OutboxEventStatus.PROCESSED:
        values.update(processed_at=now)

    event = OutboxEvent(**values)
    async with session_factory() as session:
        session.add(event)
        await session.commit()
        await session.refresh(event)
    return event


async def _get_source_file(
    session_factory: SessionFactory,
    source_file_id: uuid.UUID,
) -> SourceFile | None:
    async with session_factory() as session:
        return await session.get(SourceFile, source_file_id)


def _old_timestamp(hours: int = 48) -> datetime:
    return datetime.now(UTC) - timedelta(hours=hours)


def test_parse_source_file_key() -> None:
    user_id = uuid.uuid4()
    file_id = uuid.uuid4()

    parsed = parse_source_file_key(make_source_file_key(user_id, file_id))

    assert parsed == (user_id, file_id)
    for bad in (
        "source-files/not-a-uuid/also-bad/original",
        f"source-files/{user_id}/{file_id}/thumbnail",
        f"source-files/{user_id}/{file_id}",
        f"source-files/{user_id}/{file_id}/original/extra",
        f"other-prefix/{user_id}/{file_id}/original",
        "source-files/readme.txt",
    ):
        assert parse_source_file_key(bad) is None, bad


async def test_pass_a_abandons_stale_pending_with_failed_event_and_deletes_object(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        updated_at=_old_timestamp(),
    )
    await _create_event(session_factory, source_file.id, status=OutboxEventStatus.FAILED)
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert report.abandoned_pending == 1
    assert report.deleted_abandoned_objects == 1
    assert report.deleted_orphans == 0
    assert report.failed_deletes == 0

    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.FAILED
    assert stored.error_code == PROCESSING_ABANDONED
    assert stored.error_message is not None
    assert source_file.storage_key not in storage.objects
    assert storage.delete_calls == [source_file.storage_key]


async def test_pass_a_abandons_stale_pending_with_missing_event(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        updated_at=_old_timestamp(),
    )
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert report.abandoned_pending == 1
    assert report.deleted_abandoned_objects == 1

    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.FAILED
    assert stored.error_code == PROCESSING_ABANDONED
    assert source_file.storage_key not in storage.objects


@pytest.mark.parametrize(
    "event_status",
    [
        OutboxEventStatus.PENDING,
        OutboxEventStatus.PROCESSING,
        OutboxEventStatus.PROCESSED,
    ],
)
async def test_pass_a_skips_stale_pending_with_active_or_processed_event(
    session_factory: SessionFactory,
    event_status: OutboxEventStatus,
) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        updated_at=_old_timestamp(),
    )
    await _create_event(session_factory, source_file.id, status=event_status)
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert report.abandoned_pending == 0
    assert report.deleted_abandoned_objects == 0
    assert report.deleted_orphans == 0
    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.PENDING
    assert stored.error_code is None
    # Pass B never deletes objects of PENDING rows; they belong to Pass A.
    assert source_file.storage_key in storage.objects
    assert storage.delete_calls == []


async def test_fresh_pending_is_untouched_by_both_passes(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        updated_at=datetime.now(UTC),
    )
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert report == type(report)()
    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.PENDING
    assert source_file.storage_key in storage.objects


async def test_stored_source_file_object_is_never_deleted(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        status=SourceFileStatus.STORED,
        updated_at=_old_timestamp(),
    )
    await _create_event(session_factory, source_file.id, status=OutboxEventStatus.PROCESSED)
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert report == type(report)()
    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED
    assert source_file.storage_key in storage.objects
    assert storage.delete_calls == []


async def test_failed_row_object_is_deleted_by_pass_b(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        status=SourceFileStatus.FAILED,
        updated_at=_old_timestamp(),
    )
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert report.abandoned_pending == 0
    assert report.deleted_orphans == 1
    assert source_file.storage_key not in storage.objects
    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.FAILED


async def test_orphan_key_without_row_is_deleted(
    session_factory: SessionFactory,
) -> None:
    key = make_source_file_key(uuid.uuid4(), uuid.uuid4())
    storage = FakeObjectStorage()
    storage.seed(key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert report.deleted_orphans == 1
    assert report.abandoned_pending == 0
    assert key not in storage.objects


async def test_invalid_key_formats_are_skipped_counted_and_logged(
    session_factory: SessionFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    storage = FakeObjectStorage()
    bad_keys = [
        "source-files/not-a-uuid/also-bad/original",
        "source-files/readme.txt",
        f"source-files/{uuid.uuid4()}/{uuid.uuid4()}/thumbnail",
    ]
    for key in bad_keys:
        storage.seed(key, _OBJECT_BYTES)

    with caplog.at_level(logging.WARNING, logger="memory_vault.storage.cleanup"):
        report = await cleanup_orphan_source_files(session_factory, storage)

    assert report.deleted_orphans == 0
    assert report.skipped_malformed_keys == len(bad_keys)
    for key in bad_keys:
        assert key in storage.objects
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == len(bad_keys)
    for key in bad_keys:
        assert any(key in message for message in warnings)


async def test_delete_failures_are_best_effort_and_reported(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        updated_at=_old_timestamp(),
    )
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)
    storage.inject_failure("delete", StorageTransientError("first failure"))
    storage.inject_failure("delete", StorageTransientError("second failure"))

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert report.abandoned_pending == 1
    assert report.deleted_abandoned_objects == 0
    assert report.deleted_orphans == 0
    assert report.failed_deletes == 2
    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.FAILED
    assert stored.error_code == PROCESSING_ABANDONED
    assert source_file.storage_key in storage.objects


async def test_cleanup_is_idempotent(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        updated_at=_old_timestamp(),
    )
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    first = await cleanup_orphan_source_files(session_factory, storage)
    second = await cleanup_orphan_source_files(session_factory, storage)

    assert first.abandoned_pending == 1
    assert first.deleted_abandoned_objects == 1
    assert second == type(second)()
    assert source_file.storage_key not in storage.objects
    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.FAILED
    assert stored.error_code == PROCESSING_ABANDONED


async def test_grace_period_is_respected(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        updated_at=_old_timestamp(hours=30),
    )
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(
        session_factory,
        storage,
        grace_period=timedelta(hours=48),
    )

    assert report == type(report)()
    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.PENDING
    assert source_file.storage_key in storage.objects


async def test_prefix_filters_pass_b_iteration(session_factory: SessionFactory) -> None:
    orphan_key = make_source_file_key(uuid.uuid4(), uuid.uuid4())
    other_prefix_key = f"other-prefix/{uuid.uuid4()}/{uuid.uuid4()}/original"
    storage = FakeObjectStorage()
    storage.seed(orphan_key, _OBJECT_BYTES)
    storage.seed(other_prefix_key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(
        session_factory,
        storage,
        prefix="other-prefix/",
    )

    assert storage.iter_keys_calls == ["other-prefix/"]
    assert report.deleted_orphans == 0
    assert orphan_key in storage.objects
    assert other_prefix_key in storage.objects


async def test_pass_b_does_not_delete_pending_row_finalized_concurrently(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        updated_at=_old_timestamp(),
    )
    await _create_event(session_factory, source_file.id, status=OutboxEventStatus.PENDING)

    async def finalize() -> None:
        async with session_factory() as session:
            async with session.begin():
                await SourceFileService(session).finalize_stored(
                    source_file.id,
                    detected_mime_type="application/pdf",
                    actual_size_bytes=12,
                    sha256=_VALID_SHA256,
                )

    class _FinalizingStorage(FakeObjectStorage):
        def __init__(self) -> None:
            super().__init__()
            self.fired = False

        def iter_keys(self, prefix: str) -> AsyncIterator[str]:
            base_iterator = super().iter_keys(prefix)

            async def generator() -> AsyncIterator[str]:
                async for key in base_iterator:
                    if not self.fired:
                        self.fired = True
                        await finalize()
                    yield key

            return generator()

    storage = _FinalizingStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert storage.fired is True
    assert report.abandoned_pending == 0
    assert report.deleted_abandoned_objects == 0
    assert report.deleted_orphans == 0
    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED
    assert source_file.storage_key in storage.objects
    assert storage.delete_calls == []


async def test_pass_a_does_not_abandon_row_finalized_after_candidate_selection(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = await _create_user(session_factory)
    source_file = await _create_source_file(
        session_factory,
        user.id,
        updated_at=_old_timestamp(),
    )
    storage = FakeObjectStorage()
    storage.seed(source_file.storage_key, _OBJECT_BYTES)

    original_list = SourceFileRepository.list_stale_pending

    async def list_after_concurrent_finalize(
        self: SourceFileRepository,
        older_than: datetime,
    ) -> list[SourceFile]:
        rows = await original_list(self, older_than)
        await SourceFileService(self.session).finalize_stored(
            source_file.id,
            detected_mime_type="application/pdf",
            actual_size_bytes=12,
            sha256=_VALID_SHA256,
        )
        return rows

    monkeypatch.setattr(
        SourceFileRepository,
        "list_stale_pending",
        list_after_concurrent_finalize,
    )

    report = await cleanup_orphan_source_files(session_factory, storage)

    assert report.abandoned_pending == 0
    assert report.deleted_abandoned_objects == 0
    assert report.deleted_orphans == 0
    stored = await _get_source_file(session_factory, source_file.id)
    assert stored is not None
    assert stored.status is SourceFileStatus.STORED
    assert source_file.storage_key in storage.objects
    assert storage.delete_calls == []


async def test_cleanup_propagates_no_such_bucket_listing_error(
    session_factory: SessionFactory,
) -> None:
    storage = FakeObjectStorage()
    storage.inject_failure(
        "iter_keys",
        StorageConfigurationError("list_objects_v2 failed: NoSuchBucket (HTTP 404)"),
    )

    with pytest.raises(StorageConfigurationError, match="NoSuchBucket"):
        await cleanup_orphan_source_files(session_factory, storage)


def test_cli_main_returns_zero_on_clean_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_run() -> CleanupReport:
        return CleanupReport()

    monkeypatch.setattr(cleanup_module, "_run_cli", fake_run)

    assert cleanup_module.main() == cleanup_module.EXIT_OK


def test_cli_main_returns_one_on_delete_failures(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def fake_run() -> CleanupReport:
        return CleanupReport(failed_deletes=2)

    monkeypatch.setattr(cleanup_module, "_run_cli", fake_run)

    with caplog.at_level(logging.ERROR, logger="memory_vault.storage.cleanup"):
        assert cleanup_module.main() == cleanup_module.EXIT_DELETE_FAILURES

    assert any("delete failures" in record.getMessage() for record in caplog.records)


def test_cli_main_reports_missing_bucket_with_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def fake_run() -> CleanupReport:
        raise StorageConfigurationError("list_objects_v2 failed: NoSuchBucket (HTTP 404)")

    monkeypatch.setattr(cleanup_module, "_run_cli", fake_run)

    with caplog.at_level(logging.ERROR, logger="memory_vault.storage.cleanup"):
        code = cleanup_module.main()

    assert code == cleanup_module.EXIT_STORAGE_ERROR
    messages = [record.getMessage() for record in caplog.records]
    assert any("NoSuchBucket" in message for message in messages)
    assert any("configuration error" in message.lower() for message in messages)


def test_cli_main_reports_storage_error_with_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def fake_run() -> CleanupReport:
        raise StorageTransientError("list_objects_v2 timed out")

    monkeypatch.setattr(cleanup_module, "_run_cli", fake_run)

    with caplog.at_level(logging.ERROR, logger="memory_vault.storage.cleanup"):
        code = cleanup_module.main()

    assert code == cleanup_module.EXIT_STORAGE_ERROR
    assert any("storage error" in record.getMessage().lower() for record in caplog.records)


async def test_cleanup_propagates_no_such_bucket_delete_error(
    session_factory: SessionFactory,
) -> None:
    key = make_source_file_key(uuid.uuid4(), uuid.uuid4())
    storage = FakeObjectStorage()
    storage.seed(key, _OBJECT_BYTES)
    storage.inject_failure(
        "delete",
        StorageConfigurationError("delete_object failed: NoSuchBucket (HTTP 404)"),
    )

    with pytest.raises(StorageConfigurationError, match="NoSuchBucket"):
        await cleanup_orphan_source_files(session_factory, storage)

    assert key in storage.objects
