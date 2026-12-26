import uuid
from typing import Any

import pytest
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.content import normalize
from memory_vault.models.knowledge_item import KnowledgeItem, KnowledgeSourceType
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.models.user import User

SessionFactory = async_sessionmaker[AsyncSession]

_VALID_SHA256 = "a" * 64


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _base_values(user_id: uuid.UUID, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "user_id": user_id,
        "telegram_update_id": _unique_telegram_id(),
        "telegram_chat_id": _unique_telegram_id(),
        "telegram_message_id": _unique_telegram_id(),
        "telegram_file_id": "file-id",
        "telegram_file_unique_id": uuid.uuid4().hex[:32],
        "original_filename": "doc.pdf",
        "declared_mime_type": "application/pdf",
        "declared_size_bytes": 1024,
        "storage_key": f"source-files/{user_id}/{uuid.uuid4()}/original",
        "status": SourceFileStatus.PENDING,
    }
    values.update(overrides)
    return values


def _stored_values(user_id: uuid.UUID, **overrides: Any) -> dict[str, Any]:
    values = _base_values(
        user_id,
        status=SourceFileStatus.STORED,
        detected_mime_type="application/pdf",
        actual_size_bytes=1024,
        sha256=_VALID_SHA256,
        error_code=None,
        error_message=None,
    )
    values.update(overrides)
    return values


def _failed_values(user_id: uuid.UUID, **overrides: Any) -> dict[str, Any]:
    values = _base_values(
        user_id,
        status=SourceFileStatus.FAILED,
        sha256=None,
        actual_size_bytes=None,
        detected_mime_type=None,
        error_code="TEST_FAILURE",
        error_message="boom",
    )
    values.update(overrides)
    return values


async def _create_user(session_factory: SessionFactory) -> User:
    async with session_factory() as session:
        user = User(telegram_user_id=_unique_telegram_id(), first_name="Source")
        session.add(user)
        await session.flush()
        await session.commit()
        await session.refresh(user)
    return user


async def _insert(session_factory: SessionFactory, *objects: SourceFile) -> list[SourceFile]:
    async with session_factory() as session:
        session.add_all(objects)
        await session.commit()
        for obj in objects:
            await session.refresh(obj)
    return list(objects)


async def _expect_integrity_error(
    session_factory: SessionFactory,
    source_file: SourceFile,
) -> None:
    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(source_file)
                await session.flush()


async def _count_rows(session_factory: SessionFactory) -> int:
    async with session_factory() as session:
        total = await session.scalar(select(func.count()).select_from(SourceFile))
    return int(total or 0)


async def test_roundtrip_defaults(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    source_file = SourceFile(**_base_values(user.id))

    await _insert(session_factory, source_file)

    assert source_file.id is not None
    assert source_file.status is SourceFileStatus.PENDING
    assert source_file.detected_mime_type is None
    assert source_file.actual_size_bytes is None
    assert source_file.sha256 is None
    assert source_file.error_code is None
    assert source_file.error_message is None
    assert source_file.created_at is not None
    assert source_file.updated_at is not None


def test_model_declares_expected_constraints_and_indexes() -> None:
    table = SourceFile.__table__
    unique_names = {
        constraint.name
        for constraint in table.constraints
        if constraint.__class__.__name__ == "UniqueConstraint"
    }
    check_names = {
        constraint.name for constraint in table.constraints if hasattr(constraint, "sqltext")
    }
    index_names = {index.name for index in table.indexes}

    assert unique_names == {
        "uq_source_files_telegram_update_id",
        "uq_source_files_chat_message",
        "uq_source_files_storage_key",
    }
    assert index_names == {
        "ix_source_files_user_id_created_at",
        "ix_source_files_user_id_telegram_file_unique_id",
        "ix_source_files_pending_updated_at",
    }
    for expected in (
        "ck_source_files_declared_size_valid",
        "ck_source_files_actual_size_valid",
        "ck_source_files_sha256_valid",
        "ck_source_files_stored_consistency",
        "ck_source_files_failed_has_error_code",
        "ck_source_files_errors_only_when_failed",
        "ck_source_files_failed_is_empty",
        "ck_source_files_pending_is_empty",
        "ck_source_files_storage_key_non_empty",
    ):
        assert expected in check_names


async def test_pending_accepts_declared_size_above_20_mib_up_to_2_gib(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    source_file = SourceFile(**_base_values(user.id, declared_size_bytes=2 * 1024 * 1024 * 1024))

    await _insert(session_factory, source_file)

    assert source_file.declared_size_bytes == 2 * 1024 * 1024 * 1024


@pytest.mark.parametrize("declared_size", [0, -1, 2 * 1024 * 1024 * 1024 + 1])
async def test_declared_size_check_rejects_out_of_bounds(
    session_factory: SessionFactory,
    declared_size: int,
) -> None:
    user = await _create_user(session_factory)

    await _expect_integrity_error(
        session_factory,
        SourceFile(**_base_values(user.id, declared_size_bytes=declared_size)),
    )


@pytest.mark.parametrize("actual_size", [0, -1, 20 * 1024 * 1024 + 1])
async def test_actual_size_check_rejects_out_of_bounds(
    session_factory: SessionFactory,
    actual_size: int,
) -> None:
    user = await _create_user(session_factory)

    await _expect_integrity_error(
        session_factory,
        SourceFile(**_stored_values(user.id, actual_size_bytes=actual_size)),
    )


async def test_actual_size_accepts_exact_limit(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    source_file = SourceFile(**_stored_values(user.id, actual_size_bytes=20 * 1024 * 1024))

    await _insert(session_factory, source_file)

    assert source_file.actual_size_bytes == 20 * 1024 * 1024


@pytest.mark.parametrize(
    "bad_sha",
    ["A" * 64, "a" * 63, "a" * 63 + "-", "g" * 64, "not-a-hash", ""],
)
async def test_sha256_format_check(session_factory: SessionFactory, bad_sha: str) -> None:
    user = await _create_user(session_factory)

    await _expect_integrity_error(
        session_factory,
        SourceFile(**_stored_values(user.id, sha256=bad_sha)),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", None),
        ("actual_size_bytes", None),
        ("detected_mime_type", None),
        ("error_code", "SOME_ERROR"),
        ("error_message", "some message"),
    ],
)
async def test_stored_consistency_check(
    session_factory: SessionFactory,
    field: str,
    value: Any,
) -> None:
    user = await _create_user(session_factory)

    await _expect_integrity_error(
        session_factory,
        SourceFile(**_stored_values(user.id, **{field: value})),
    )


async def test_stored_row_accepts_valid_combination(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    source_file = SourceFile(**_stored_values(user.id))

    await _insert(session_factory, source_file)

    assert source_file.status is SourceFileStatus.STORED


async def test_failed_requires_error_code(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)

    await _expect_integrity_error(
        session_factory,
        SourceFile(**_failed_values(user.id, error_code=None)),
    )

    valid = SourceFile(**_failed_values(user.id))
    await _insert(session_factory, valid)
    assert valid.status is SourceFileStatus.FAILED


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", _VALID_SHA256),
        ("actual_size_bytes", 1024),
        ("detected_mime_type", "application/pdf"),
    ],
)
async def test_failed_rows_cannot_carry_stored_integrity_fields(
    session_factory: SessionFactory,
    field: str,
    value: Any,
) -> None:
    user = await _create_user(session_factory)

    await _expect_integrity_error(
        session_factory,
        SourceFile(**_failed_values(user.id, **{field: value})),
    )


async def test_failed_accepts_missing_error_message(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    source_file = SourceFile(**_failed_values(user.id, error_message=None))

    await _insert(session_factory, source_file)

    assert source_file.error_message is None


@pytest.mark.parametrize("status", [SourceFileStatus.PENDING, SourceFileStatus.STORED])
@pytest.mark.parametrize(
    ("field", "value"),
    [("error_code", "X"), ("error_message", "y")],
)
async def test_error_fields_only_allowed_when_failed(
    session_factory: SessionFactory,
    status: SourceFileStatus,
    field: str,
    value: str,
) -> None:
    user = await _create_user(session_factory)
    values = (
        _stored_values(user.id, **{field: value})
        if status is SourceFileStatus.STORED
        else _base_values(user.id, **{field: value})
    )

    await _expect_integrity_error(session_factory, SourceFile(**values))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", _VALID_SHA256),
        ("actual_size_bytes", 1),
        ("detected_mime_type", "application/pdf"),
        ("error_code", "X"),
        ("error_message", "y"),
    ],
)
async def test_pending_is_empty_check(
    session_factory: SessionFactory,
    field: str,
    value: Any,
) -> None:
    user = await _create_user(session_factory)

    await _expect_integrity_error(
        session_factory,
        SourceFile(**_base_values(user.id, **{field: value})),
    )


async def test_storage_key_non_empty_check(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)

    await _expect_integrity_error(
        session_factory,
        SourceFile(**_base_values(user.id, storage_key="")),
    )


async def test_status_check_rejects_unknown_value(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    source_file = SourceFile(**_base_values(user.id))

    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(source_file)
                await session.flush()
                await session.execute(
                    text("UPDATE source_files SET status = 'UNKNOWN' WHERE id = :id"),
                    {"id": source_file.id},
                )


async def test_unique_telegram_update_id(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    update_id = _unique_telegram_id()
    first = SourceFile(**_base_values(user.id, telegram_update_id=update_id))
    await _insert(session_factory, first)

    await _expect_integrity_error(
        session_factory,
        SourceFile(
            **_base_values(
                user.id,
                telegram_update_id=update_id,
                telegram_message_id=_unique_telegram_id(),
            )
        ),
    )


async def test_unique_chat_and_message(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    chat_id = _unique_telegram_id()
    message_id = _unique_telegram_id()
    first = SourceFile(
        **_base_values(
            user.id,
            telegram_chat_id=chat_id,
            telegram_message_id=message_id,
        )
    )
    await _insert(session_factory, first)

    await _expect_integrity_error(
        session_factory,
        SourceFile(
            **_base_values(
                user.id,
                telegram_chat_id=chat_id,
                telegram_message_id=message_id,
                telegram_update_id=_unique_telegram_id(),
            )
        ),
    )


async def test_unique_storage_key(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    storage_key = f"source-files/{user.id}/{uuid.uuid4()}/original"
    first = SourceFile(**_base_values(user.id, storage_key=storage_key))
    await _insert(session_factory, first)

    await _expect_integrity_error(
        session_factory,
        SourceFile(**_base_values(user.id, storage_key=storage_key)),
    )


async def test_same_file_unique_id_in_new_message_is_allowed(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    file_unique_id = uuid.uuid4().hex[:32]
    first = SourceFile(**_base_values(user.id, telegram_file_unique_id=file_unique_id))
    second = SourceFile(**_base_values(user.id, telegram_file_unique_id=file_unique_id))

    await _insert(session_factory, first, second)

    assert await _count_rows(session_factory) == 2


async def test_user_delete_cascades_to_source_files(session_factory: SessionFactory) -> None:
    user = await _create_user(session_factory)
    source_file = SourceFile(**_base_values(user.id))
    await _insert(session_factory, source_file)

    async with session_factory() as session:
        await session.execute(delete(User).where(User.id == user.id))
        await session.commit()

        remaining = await session.scalar(
            select(func.count()).select_from(SourceFile).where(SourceFile.id == source_file.id)
        )

    assert remaining == 0


async def test_knowledge_item_source_id_is_a_soft_reference(
    session_factory: SessionFactory,
) -> None:
    user = await _create_user(session_factory)
    source_file = SourceFile(**_base_values(user.id))
    await _insert(session_factory, source_file)
    content = f"source_file:{source_file.id}"

    async with session_factory() as session:
        item = KnowledgeItem(
            user_id=user.id,
            source_type=KnowledgeSourceType.PDF,
            source_id=source_file.id,
            content=content,
            content_hash=normalize(content).content_hash,
        )
        session.add(item)
        await session.commit()
        await session.refresh(item)

        await session.execute(delete(SourceFile).where(SourceFile.id == source_file.id))
        await session.commit()

        stored_item = await session.get(KnowledgeItem, item.id)

    assert stored_item is not None
    assert stored_item.source_id == source_file.id
