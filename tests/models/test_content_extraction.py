import uuid
from hashlib import sha256
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.user import User

SessionFactory = async_sessionmaker[AsyncSession]

_DEFAULT_CONTENT = "extracted content"
_DEFAULT_CONTENT_HASH = sha256(_DEFAULT_CONTENT.encode("utf-8")).hexdigest()


def _hash(content: str) -> str:
    return sha256(content.encode("utf-8")).hexdigest()


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


async def _create_knowledge_item(session_factory: SessionFactory) -> KnowledgeItem:
    async with session_factory() as session:
        user = User(
            telegram_user_id=_unique_telegram_id(),
            first_name="Extraction",
        )
        session.add(user)
        await session.flush()

        item = KnowledgeItem(
            user_id=user.id,
            source_type=KnowledgeSourceType.URL,
            source_id=uuid.uuid4(),
            title="source item",
            content="source item content",
            content_hash=_hash("source item content"),
            status=KnowledgeItemStatus.PENDING,
        )
        session.add(item)
        await session.commit()
        await session.refresh(item)

    return item


def _success(
    knowledge_item_id: uuid.UUID,
    *,
    extractor_type: ExtractorType | None = ExtractorType.TEXT,
    extractor_version: int | None = 1,
    title: str | None = "extracted title",
    content: str | None = _DEFAULT_CONTENT,
    content_hash: str | None = _DEFAULT_CONTENT_HASH,
    extraction_metadata: dict[str, Any] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    empty_reason: str | None = None,
) -> ContentExtraction:
    return ContentExtraction(
        knowledge_item_id=knowledge_item_id,
        status=ExtractionStatus.SUCCESS,
        extractor_type=extractor_type,
        extractor_version=extractor_version,
        title=title,
        content=content,
        content_hash=content_hash,
        extraction_metadata=extraction_metadata if extraction_metadata is not None else {},
        error_code=error_code,
        error_message=error_message,
        empty_reason=empty_reason,
    )


def _empty(
    knowledge_item_id: uuid.UUID,
    *,
    extractor_type: ExtractorType | None = ExtractorType.TEXT,
    extractor_version: int | None = 1,
    title: str | None = None,
    content: str | None = None,
    content_hash: str | None = None,
    extraction_metadata: dict[str, Any] | None = None,
    empty_reason: str | None = "EMPTY_TEXT",
    error_code: str | None = None,
    error_message: str | None = None,
) -> ContentExtraction:
    return ContentExtraction(
        knowledge_item_id=knowledge_item_id,
        status=ExtractionStatus.EMPTY,
        extractor_type=extractor_type,
        extractor_version=extractor_version,
        title=title,
        content=content,
        content_hash=content_hash,
        extraction_metadata=extraction_metadata if extraction_metadata is not None else {},
        empty_reason=empty_reason,
        error_code=error_code,
        error_message=error_message,
    )


def _failed(
    knowledge_item_id: uuid.UUID,
    *,
    extractor_type: ExtractorType | None = ExtractorType.TEXT,
    extractor_version: int | None = 1,
    title: str | None = None,
    content: str | None = None,
    content_hash: str | None = None,
    extraction_metadata: dict[str, Any] | None = None,
    error_code: str | None = "EXTRACTION_FAILED",
    error_message: str | None = "boom",
    empty_reason: str | None = None,
) -> ContentExtraction:
    return ContentExtraction(
        knowledge_item_id=knowledge_item_id,
        status=ExtractionStatus.FAILED,
        extractor_type=extractor_type,
        extractor_version=extractor_version,
        title=title,
        content=content,
        content_hash=content_hash,
        extraction_metadata=extraction_metadata if extraction_metadata is not None else {},
        error_code=error_code,
        error_message=error_message,
        empty_reason=empty_reason,
    )


async def _insert(
    session_factory: SessionFactory,
    extraction: ContentExtraction,
) -> ContentExtraction:
    async with session_factory() as session:
        session.add(extraction)
        await session.commit()
        await session.refresh(extraction)

    return extraction


async def _expect_integrity_error(
    session_factory: SessionFactory,
    extraction: ContentExtraction,
) -> None:
    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(extraction)
                await session.flush()


async def _expect_raw_integrity_error(
    session_factory: SessionFactory,
    statement: str,
    parameters: dict[str, Any],
) -> None:
    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                await session.execute(text(statement), parameters)


async def _count(session_factory: SessionFactory, *, item_id: uuid.UUID) -> int:
    async with session_factory() as session:
        total = await session.scalar(
            select(func.count())
            .select_from(ContentExtraction)
            .where(ContentExtraction.knowledge_item_id == item_id)
        )

    return int(total or 0)


async def test_success_round_trips_all_fields(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)
    metadata = {"links": ["https://example.com/page"]}

    created = await _insert(
        session_factory,
        _success(item.id, extraction_metadata=metadata),
    )

    async with session_factory() as session:
        stored = await session.get(ContentExtraction, created.id)

    assert stored is not None
    assert isinstance(stored.id, uuid.UUID)
    assert stored.knowledge_item_id == item.id
    assert stored.extractor_type == ExtractorType.TEXT
    assert stored.extractor_version == 1
    assert stored.status == ExtractionStatus.SUCCESS
    assert stored.title == "extracted title"
    assert stored.content == _DEFAULT_CONTENT
    assert stored.content_hash == _DEFAULT_CONTENT_HASH
    assert stored.extraction_metadata == metadata
    assert stored.error_code is None
    assert stored.error_message is None
    assert stored.empty_reason is None
    assert stored.created_at is not None
    assert stored.created_at.tzinfo is not None
    assert stored.updated_at is not None
    assert stored.updated_at.tzinfo is not None


async def test_empty_round_trips_all_fields(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)
    metadata = {"reason_detail": "no text nodes"}

    created = await _insert(
        session_factory,
        _empty(item.id, empty_reason="EMPTY_TEXT", extraction_metadata=metadata),
    )

    async with session_factory() as session:
        stored = await session.get(ContentExtraction, created.id)

    assert stored is not None
    assert stored.status == ExtractionStatus.EMPTY
    assert stored.extractor_type == ExtractorType.TEXT
    assert stored.extractor_version == 1
    assert stored.title is None
    assert stored.content is None
    assert stored.content_hash is None
    assert stored.empty_reason == "EMPTY_TEXT"
    assert stored.extraction_metadata == metadata
    assert stored.error_code is None
    assert stored.error_message is None


async def test_failed_round_trips_extractor_fields(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    created = await _insert(
        session_factory,
        _failed(
            item.id,
            extractor_type=ExtractorType.PDF,
            extractor_version=3,
            error_code="ENCRYPTED_PDF",
            error_message="cannot decrypt",
        ),
    )

    async with session_factory() as session:
        stored = await session.get(ContentExtraction, created.id)

    assert stored is not None
    assert stored.status == ExtractionStatus.FAILED
    assert stored.extractor_type == ExtractorType.PDF
    assert stored.extractor_version == 3
    assert stored.content is None
    assert stored.content_hash is None
    assert stored.error_code == "ENCRYPTED_PDF"
    assert stored.error_message == "cannot decrypt"
    assert stored.empty_reason is None


async def test_failed_allows_null_extractor_fields(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    created = await _insert(
        session_factory,
        _failed(item.id, extractor_type=None, extractor_version=None),
    )

    async with session_factory() as session:
        stored = await session.get(ContentExtraction, created.id)

    assert stored is not None
    assert stored.status == ExtractionStatus.FAILED
    assert stored.extractor_type is None
    assert stored.extractor_version is None


def test_extraction_metadata_maps_to_metadata_column() -> None:
    table = ContentExtraction.__table__

    assert "metadata" in table.c
    assert "extraction_metadata" not in table.c

    column = ContentExtraction.extraction_metadata.property.columns[0]

    assert column.name == "metadata"
    assert isinstance(ContentExtraction.metadata, sa.MetaData)


async def test_server_default_metadata_is_empty_object(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)
    extraction_id = uuid.uuid4()

    async with session_factory() as session:
        await session.execute(
            text(
                "INSERT INTO content_extractions "
                "(id, knowledge_item_id, status, error_code) "
                "VALUES (:id, :knowledge_item_id, 'FAILED', 'EXTRACTION_FAILED')"
            ),
            {"id": str(extraction_id), "knowledge_item_id": str(item.id)},
        )
        row = (
            await session.execute(
                text(
                    "SELECT metadata AS extraction_metadata FROM content_extractions WHERE id = :id"
                ),
                {"id": str(extraction_id)},
            )
        ).first()

    assert row is not None
    assert row.extraction_metadata == {}


@pytest.mark.parametrize(
    ("content", "content_hash"),
    [
        ("extracted content", None),
        (None, None),
    ],
)
async def test_success_requires_content_and_hash(
    session_factory: SessionFactory,
    content: str | None,
    content_hash: str | None,
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _expect_integrity_error(
        session_factory,
        _success(item.id, content=content, content_hash=content_hash),
    )

    assert await _count(session_factory, item_id=item.id) == 0


@pytest.mark.parametrize(
    "invalid",
    [
        {"error_code": "SOME_ERROR"},
        {"error_message": "boom"},
        {"empty_reason": "EMPTY_TEXT"},
    ],
)
async def test_success_rejects_error_and_empty_fields(
    session_factory: SessionFactory,
    invalid: dict[str, Any],
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _expect_integrity_error(
        session_factory,
        _success(item.id, **invalid),
    )

    assert await _count(session_factory, item_id=item.id) == 0


@pytest.mark.parametrize(
    "invalid",
    [
        {"empty_reason": None},
        {"content": "unexpected", "content_hash": _hash("unexpected")},
    ],
)
async def test_empty_rejects_inconsistent_fields(
    session_factory: SessionFactory,
    invalid: dict[str, Any],
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _expect_integrity_error(
        session_factory,
        _empty(item.id, **invalid),
    )

    assert await _count(session_factory, item_id=item.id) == 0


@pytest.mark.parametrize(
    "invalid",
    [
        {"error_code": None},
        {"content": "unexpected", "content_hash": _hash("unexpected")},
    ],
)
async def test_failed_rejects_inconsistent_fields(
    session_factory: SessionFactory,
    invalid: dict[str, Any],
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _expect_integrity_error(
        session_factory,
        _failed(item.id, **invalid),
    )

    assert await _count(session_factory, item_id=item.id) == 0


@pytest.mark.parametrize(
    "extractor_fields",
    [
        {"extractor_type": None, "extractor_version": 1},
        {"extractor_type": ExtractorType.TEXT, "extractor_version": None},
    ],
)
async def test_extractor_type_and_version_must_be_paired(
    session_factory: SessionFactory,
    extractor_fields: dict[str, Any],
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _expect_integrity_error(
        session_factory,
        _failed(item.id, **extractor_fields),
    )

    assert await _count(session_factory, item_id=item.id) == 0


async def test_terminal_status_requires_extractor_fields(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _expect_integrity_error(
        session_factory,
        _success(item.id, extractor_type=None, extractor_version=None),
    )
    await _expect_integrity_error(
        session_factory,
        _empty(item.id, extractor_type=None, extractor_version=None),
    )

    assert await _count(session_factory, item_id=item.id) == 0


async def test_extractor_version_must_be_positive(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _expect_integrity_error(
        session_factory,
        _failed(item.id, extractor_version=0),
    )

    assert await _count(session_factory, item_id=item.id) == 0


async def test_unknown_status_is_rejected(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _expect_raw_integrity_error(
        session_factory,
        "INSERT INTO content_extractions (id, knowledge_item_id, status) "
        "VALUES (:id, :knowledge_item_id, 'BOGUS')",
        {"id": str(uuid.uuid4()), "knowledge_item_id": str(item.id)},
    )


async def test_unknown_extractor_type_is_rejected(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _expect_raw_integrity_error(
        session_factory,
        "INSERT INTO content_extractions "
        "(id, knowledge_item_id, extractor_type, extractor_version, status, error_code) "
        "VALUES (:id, :knowledge_item_id, 'BOGUS', 1, 'FAILED', 'EXTRACTION_FAILED')",
        {"id": str(uuid.uuid4()), "knowledge_item_id": str(item.id)},
    )


async def test_deleting_knowledge_item_cascades_extractions(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)
    await _insert(session_factory, _success(item.id))

    async with session_factory() as session:
        stored_item = await session.get(KnowledgeItem, item.id)
        assert stored_item is not None

        await session.delete(stored_item)
        await session.commit()

    assert await _count(session_factory, item_id=item.id) == 0


async def test_duplicate_success_for_same_key_is_rejected(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)
    await _insert(session_factory, _success(item.id))

    await _expect_integrity_error(
        session_factory,
        _success(item.id, content="second extraction", content_hash=_hash("second extraction")),
    )

    assert await _count(session_factory, item_id=item.id) == 1


async def test_empty_after_success_for_same_key_is_rejected(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)
    await _insert(session_factory, _success(item.id))

    await _expect_integrity_error(session_factory, _empty(item.id))

    assert await _count(session_factory, item_id=item.id) == 1


async def test_multiple_failed_rows_for_same_key_are_allowed(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _insert(session_factory, _failed(item.id))
    await _insert(session_factory, _failed(item.id, error_message="second failure"))

    assert await _count(session_factory, item_id=item.id) == 2


async def test_distinct_versions_and_extractor_types_coexist(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)

    await _insert(session_factory, _success(item.id, extractor_version=1))
    await _insert(
        session_factory,
        _success(item.id, extractor_version=2, content="v2", content_hash=_hash("v2")),
    )
    await _insert(
        session_factory,
        _success(item.id, extractor_type=ExtractorType.WEB_PAGE, extractor_version=1),
    )

    assert await _count(session_factory, item_id=item.id) == 3


async def test_extractions_do_not_mutate_knowledge_item(
    session_factory: SessionFactory,
) -> None:
    item = await _create_knowledge_item(session_factory)
    original_content = item.content
    original_hash = item.content_hash
    original_status = item.status

    await _insert(session_factory, _success(item.id))
    await _insert(session_factory, _failed(item.id, extractor_version=2))

    async with session_factory() as session:
        stored = await session.get(KnowledgeItem, item.id)

    assert stored is not None
    assert stored.content == original_content
    assert stored.content_hash == original_hash
    assert stored.status == original_status
