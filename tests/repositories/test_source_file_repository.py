import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.models.user import User
from memory_vault.repositories.source_files import SourceFileRepository

SessionFactory = async_sessionmaker[AsyncSession]

_VALID_SHA256 = "b" * 64


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


async def _create_user(session_factory: SessionFactory) -> User:
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Repo")
        session.add(user)
        await session.flush()
        await session.commit()
        await session.refresh(user)
    return user


def _kwargs(user_id: uuid.UUID, **overrides: Any) -> dict[str, Any]:
    source_file_id = uuid.uuid4()
    values: dict[str, Any] = {
        "source_file_id": source_file_id,
        "user_id": user_id,
        "telegram_update_id": _unique_telegram_id(),
        "telegram_chat_id": _unique_telegram_id(),
        "telegram_message_id": _unique_telegram_id(),
        "telegram_file_id": "file-id",
        "telegram_file_unique_id": uuid.uuid4().hex[:32],
        "original_filename": "doc.pdf",
        "declared_mime_type": "application/pdf",
        "declared_size_bytes": 1234,
        "storage_key": f"source-files/{user_id}/{source_file_id}/original",
    }
    values.update(overrides)
    return values


async def _create(
    session_factory: SessionFactory,
    user_id: uuid.UUID,
    **overrides: Any,
) -> SourceFile | None:
    async with session_factory() as session:
        repo = SourceFileRepository(session)
        source_file = await repo.create_if_absent(**_kwargs(user_id, **overrides))
        await session.commit()
        return source_file


async def _count(session_factory: SessionFactory) -> int:
    async with session_factory() as session:
        total = await session.scalar(select(func.count()).select_from(SourceFile))
    return int(total or 0)


async def test_create_if_absent_persists_pending_row(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    kwargs = _kwargs(user.id)

    async with session_factory() as session:
        repo = SourceFileRepository(session)
        created = await repo.create_if_absent(**kwargs)
        await session.commit()

        assert created is not None
        fetched = await repo.get_by_id(created.id)

    assert created.id == kwargs["source_file_id"]
    assert created.user_id == user.id
    assert created.status is SourceFileStatus.PENDING
    assert created.storage_key == kwargs["storage_key"]
    assert created.telegram_file_id == "file-id"
    assert created.original_filename == "doc.pdf"
    assert created.declared_mime_type == "application/pdf"
    assert created.declared_size_bytes == 1234
    assert created.detected_mime_type is None
    assert fetched is not None
    assert fetched.id == created.id


async def test_duplicate_update_id_returns_none_and_creates_no_row(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    update_id = _unique_telegram_id()
    first = await _create(session_factory, user.id, telegram_update_id=update_id)
    assert first is not None

    duplicate = await _create(session_factory, user.id, telegram_update_id=update_id)

    assert duplicate is None
    assert await _count(session_factory) == 1


async def test_duplicate_chat_message_returns_none_and_creates_no_row(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    chat_id = _unique_telegram_id()
    message_id = _unique_telegram_id()
    first = await _create(
        session_factory,
        user.id,
        telegram_chat_id=chat_id,
        telegram_message_id=message_id,
    )
    assert first is not None

    duplicate = await _create(
        session_factory,
        user.id,
        telegram_chat_id=chat_id,
        telegram_message_id=message_id,
        telegram_update_id=_unique_telegram_id(),
    )

    assert duplicate is None
    assert await _count(session_factory) == 1


async def test_same_file_unique_id_creates_new_row(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    file_unique_id = uuid.uuid4().hex[:32]

    first = await _create(session_factory, user.id, telegram_file_unique_id=file_unique_id)
    second = await _create(session_factory, user.id, telegram_file_unique_id=file_unique_id)

    assert first is not None
    assert second is not None
    assert first.id != second.id
    assert first.storage_key != second.storage_key
    assert await _count(session_factory) == 2


async def test_get_by_storage_key_and_get_for_update(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    created = await _create(session_factory, user.id)
    assert created is not None

    async with session_factory() as session:
        repo = SourceFileRepository(session)
        by_key = await repo.get_by_storage_key(created.storage_key)
        locked = await repo.get_for_update(created.id)
        missing_key = await repo.get_by_storage_key("missing")
        missing_id = await repo.get_by_id(uuid.uuid4())

    assert by_key is not None
    assert by_key.id == created.id
    assert locked is not None
    assert locked.id == created.id
    assert missing_key is None
    assert missing_id is None


async def test_mark_stored_updates_row(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    created = await _create(session_factory, user.id)
    assert created is not None

    async with session_factory() as session:
        repo = SourceFileRepository(session)
        updated = await repo.mark_stored(
            created.id,
            detected_mime_type="application/pdf",
            actual_size_bytes=2048,
            sha256=_VALID_SHA256,
        )
        await session.commit()
        refreshed = await repo.get_by_id(created.id)

    assert updated is not None
    assert updated.status is SourceFileStatus.STORED
    assert updated.detected_mime_type == "application/pdf"
    assert updated.actual_size_bytes == 2048
    assert updated.sha256 == _VALID_SHA256
    assert updated.error_code is None
    assert updated.error_message is None
    assert refreshed is not None
    assert refreshed.status is SourceFileStatus.STORED


async def test_mark_failed_updates_row(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    created = await _create(session_factory, user.id)
    assert created is not None

    async with session_factory() as session:
        repo = SourceFileRepository(session)
        updated = await repo.mark_failed(
            created.id,
            error_code="SOURCE_FILE_TOO_LARGE",
            error_message="too big",
        )
        await session.commit()
        refreshed = await repo.get_by_id(created.id)

    assert updated is not None
    assert updated.status is SourceFileStatus.FAILED
    assert updated.error_code == "SOURCE_FILE_TOO_LARGE"
    assert updated.error_message == "too big"
    assert refreshed is not None
    assert refreshed.status is SourceFileStatus.FAILED


async def test_mark_methods_return_none_for_missing_row(
    session_factory: SessionFactory,
) -> None:
    async with session_factory() as session:
        repo = SourceFileRepository(session)
        stored = await repo.mark_stored(
            uuid.uuid4(),
            detected_mime_type="application/pdf",
            actual_size_bytes=1,
            sha256=_VALID_SHA256,
        )
        failed = await repo.mark_failed(
            uuid.uuid4(),
            error_code="X",
            error_message=None,
        )

    assert stored is None
    assert failed is None


async def test_mark_stored_is_noop_when_not_pending(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    failed = await _create(session_factory, user.id)
    assert failed is not None
    stored = await _create(session_factory, user.id)
    assert stored is not None

    async with session_factory() as session:
        repo = SourceFileRepository(session)
        await repo.mark_failed(failed.id, error_code="TEST_FAILED", error_message="boom")
        await session.commit()

    async with session_factory() as session:
        repo = SourceFileRepository(session)
        result_failed = await repo.mark_stored(
            failed.id,
            detected_mime_type="application/pdf",
            actual_size_bytes=10,
            sha256=_VALID_SHA256,
        )
        await repo.mark_stored(
            stored.id,
            detected_mime_type="application/pdf",
            actual_size_bytes=10,
            sha256=_VALID_SHA256,
        )
        await session.commit()

    async with session_factory() as session:
        repo = SourceFileRepository(session)
        result_stored = await repo.mark_stored(
            stored.id,
            detected_mime_type="application/pdf",
            actual_size_bytes=99,
            sha256="c" * 64,
        )
        await session.commit()
        failed_row = await repo.get_by_id(failed.id)
        stored_row = await repo.get_by_id(stored.id)

    assert result_failed is None
    assert result_stored is None
    assert failed_row is not None
    assert failed_row.status is SourceFileStatus.FAILED
    assert failed_row.error_code == "TEST_FAILED"
    assert failed_row.sha256 is None
    assert stored_row is not None
    assert stored_row.status is SourceFileStatus.STORED
    assert stored_row.actual_size_bytes == 10
    assert stored_row.sha256 == _VALID_SHA256


async def test_mark_failed_is_noop_when_not_pending(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    stored = await _create(session_factory, user.id)
    assert stored is not None
    failed = await _create(session_factory, user.id)
    assert failed is not None

    async with session_factory() as session:
        repo = SourceFileRepository(session)
        await repo.mark_stored(
            stored.id,
            detected_mime_type="application/pdf",
            actual_size_bytes=10,
            sha256=_VALID_SHA256,
        )
        await repo.mark_failed(failed.id, error_code="FIRST", error_message="one")
        await session.commit()

    async with session_factory() as session:
        repo = SourceFileRepository(session)
        stored_result = await repo.mark_failed(
            stored.id,
            error_code="OVERWRITE",
            error_message="nope",
        )
        failed_result = await repo.mark_failed(
            failed.id,
            error_code="SECOND",
            error_message="two",
        )
        await session.commit()
        stored_row = await repo.get_by_id(stored.id)
        failed_row = await repo.get_by_id(failed.id)

    assert stored_result is None
    assert failed_result is None
    assert stored_row is not None
    assert stored_row.status is SourceFileStatus.STORED
    assert stored_row.error_code is None
    assert failed_row is not None
    assert failed_row.status is SourceFileStatus.FAILED
    assert failed_row.error_code == "FIRST"
    assert failed_row.error_message == "one"


async def test_list_stale_pending_filters_status_and_age(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    old_pending = await _create(session_factory, user.id)
    fresh_pending = await _create(session_factory, user.id)
    old_stored = await _create(session_factory, user.id)
    old_failed = await _create(session_factory, user.id)
    assert old_pending is not None
    assert fresh_pending is not None
    assert old_stored is not None
    assert old_failed is not None

    cutoff = datetime.now(UTC) - timedelta(hours=24)
    old_time = cutoff - timedelta(hours=1)

    async with session_factory() as session:
        await session.execute(
            update(SourceFile)
            .where(SourceFile.id.in_([old_pending.id, old_stored.id, old_failed.id]))
            .values(updated_at=old_time)
        )
        repo = SourceFileRepository(session)
        await repo.mark_stored(
            old_stored.id,
            detected_mime_type="application/pdf",
            actual_size_bytes=10,
            sha256=_VALID_SHA256,
        )
        await repo.mark_failed(old_failed.id, error_code="X", error_message="y")
        await session.execute(
            update(SourceFile)
            .where(SourceFile.id.in_([old_stored.id, old_failed.id]))
            .values(updated_at=old_time)
        )
        await session.commit()

        stale = await repo.list_stale_pending(cutoff)

    assert [row.id for row in stale] == [old_pending.id]
    assert fresh_pending.id not in {row.id for row in stale}


async def test_list_stale_pending_orders_by_updated_at_then_id(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    first = await _create(session_factory, user.id)
    second = await _create(session_factory, user.id)
    assert first is not None
    assert second is not None
    cutoff = datetime.now(UTC) - timedelta(hours=1)
    older = cutoff - timedelta(hours=2)
    newer = cutoff - timedelta(hours=1)

    async with session_factory() as session:
        await session.execute(
            update(SourceFile).where(SourceFile.id == first.id).values(updated_at=newer)
        )
        await session.execute(
            update(SourceFile).where(SourceFile.id == second.id).values(updated_at=older)
        )
        await session.commit()

        stale = await SourceFileRepository(session).list_stale_pending(cutoff)

    assert [row.id for row in stale] == [second.id, first.id]


async def test_cleanup_helper_deletes_rows_for_test_isolation(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    created = await _create(session_factory, user.id)
    assert created is not None

    async with session_factory() as session:
        await session.execute(delete(SourceFile).where(SourceFile.user_id == user.id))
        await session.commit()

    assert await _count(session_factory) == 0
