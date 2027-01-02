import asyncio
import uuid
from dataclasses import dataclass
from typing import Any, ClassVar, NoReturn

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content import normalize
from memory_vault.content.extraction import (
    EmptyExtractionResult,
    ExtractionError,
    ExtractionResult,
    ExtractionStatus,
    ExtractorType,
    RetryableExtractionError,
    TerminalExtractionError,
    TextExtractor,
    TextInput,
    WebPageInput,
)
from memory_vault.content.extraction.web.errors import WEB_HOST_BLOCKED
from memory_vault.models.chunk_embedding_set import ChunkEmbeddingSet
from memory_vault.models.content_chunk_set import ContentChunkSet
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.models.user import User
from memory_vault.repositories.content_extractions import ContentExtractionRepository
from memory_vault.services import content_extraction as content_extraction_module
from memory_vault.services.content_chunking import CHUNKING_REQUESTED_EVENT_TYPE
from memory_vault.services.content_extraction import (
    ContentExtractionOutcome,
    ContentExtractionResult,
    ContentExtractionService,
)
from memory_vault.services.outbox import PermanentOutboxError

SessionFactory = async_sessionmaker[AsyncSession]


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


def _real_session_factory(engine: AsyncEngine) -> SessionFactory:
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


async def _create_item(
    session_factory: SessionFactory,
    *,
    source_type: KnowledgeSourceType = KnowledgeSourceType.TELEGRAM_MESSAGE,
    content: str = "Some source text.",
    title: str | None = "Source title",
) -> KnowledgeItem:
    async with session_factory() as session:
        user = User(
            telegram_user_id=_unique_telegram_id(),
            first_name="Extraction",
        )
        session.add(user)
        await session.flush()

        item = KnowledgeItem(
            user_id=user.id,
            source_type=source_type,
            source_id=uuid.uuid4(),
            title=title,
            content=content,
            content_hash=normalize(content).content_hash,
            status=KnowledgeItemStatus.PENDING,
        )
        session.add(item)
        await session.commit()
        await session.refresh(item)

    return item


async def _cleanup(session_factory: SessionFactory, *, user_id: uuid.UUID) -> None:
    async with session_factory() as session:
        item_ids = list(
            (
                await session.scalars(
                    select(KnowledgeItem.id).where(KnowledgeItem.user_id == user_id)
                )
            ).all()
        )
        aggregate_ids = list(item_ids)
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
            if chunk_set_ids:
                embedding_set_ids = list(
                    (
                        await session.scalars(
                            select(ChunkEmbeddingSet.id).where(
                                ChunkEmbeddingSet.chunk_set_id.in_(chunk_set_ids)
                            )
                        )
                    ).all()
                )
                aggregate_ids.extend(embedding_set_ids)
        if aggregate_ids:
            await session.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(aggregate_ids))
            )
        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()


async def _count_extractions(
    session_factory: SessionFactory,
    *,
    item_id: uuid.UUID,
) -> int:
    async with session_factory() as session:
        total = await session.scalar(
            select(func.count())
            .select_from(ContentExtraction)
            .where(ContentExtraction.knowledge_item_id == item_id)
        )

    return int(total or 0)


async def _rows(
    session_factory: SessionFactory,
    *,
    item_id: uuid.UUID,
) -> list[ContentExtraction]:
    async with session_factory() as session:
        result = await session.scalars(
            select(ContentExtraction).where(ContentExtraction.knowledge_item_id == item_id)
        )

        return list(result.all())


async def _get_terminal(
    session_factory: SessionFactory,
    *,
    item_id: uuid.UUID,
    extractor_type: ExtractorType = ExtractorType.TEXT,
    extractor_version: int = 1,
) -> ContentExtraction | None:
    async with session_factory() as session:
        return await ContentExtractionRepository(session).get_terminal(
            knowledge_item_id=item_id,
            extractor_type=extractor_type,
            extractor_version=extractor_version,
        )


class _FakeWebExtractor:
    extractor_type: ClassVar[ExtractorType] = ExtractorType.WEB_PAGE
    version: ClassVar[int] = 1

    def __init__(
        self,
        *,
        result: ExtractionResult | None = None,
        error: ExtractionError | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.inputs: list[WebPageInput] = []

    async def extract(self, source: WebPageInput) -> ExtractionResult:
        self.inputs.append(source)
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


@dataclass(frozen=True, slots=True)
class _ItemSnapshot:
    content: str
    content_hash: str
    status: KnowledgeItemStatus
    title: str | None
    source_type: KnowledgeSourceType
    source_id: uuid.UUID


async def _snapshot(
    session_factory: SessionFactory,
    *,
    item_id: uuid.UUID,
) -> _ItemSnapshot:
    async with session_factory() as session:
        item = await session.get(KnowledgeItem, item_id)

        assert item is not None

        return _ItemSnapshot(
            content=item.content,
            content_hash=item.content_hash,
            status=item.status,
            title=item.title,
            source_type=item.source_type,
            source_id=item.source_id,
        )


async def test_success_persists_success_row(session_factory: SessionFactory) -> None:
    text = "  Hello   world \n\nSee https://example.com/page for details"
    item = await _create_item(session_factory, content=text, title="My title")

    try:
        before = await _snapshot(session_factory, item_id=item.id)

        async with session_factory() as session:
            result = await ContentExtractionService(session).extract_for_item(item.id)

        assert result.outcome is ContentExtractionOutcome.PERSISTED
        assert result.status is ExtractionStatus.SUCCESS

        row = await _get_terminal(session_factory, item_id=item.id)

        assert row is not None
        normalized = normalize(text)
        assert row.status is ExtractionStatus.SUCCESS
        assert row.content == normalized.content
        assert row.content_hash == normalized.content_hash
        assert row.title == "My title"
        assert row.extraction_metadata == {"links": ["https://example.com/page"]}
        assert row.extractor_type is ExtractorType.TEXT
        assert row.extractor_version == 1
        assert row.empty_reason is None
        assert await _snapshot(session_factory, item_id=item.id) == before
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_empty_extraction_persists_empty_row(
    session_factory: SessionFactory,
) -> None:
    item = await _create_item(session_factory, content="", title="Should not persist")

    try:
        async with session_factory() as session:
            result = await ContentExtractionService(session).extract_for_item(item.id)

        assert result.outcome is ContentExtractionOutcome.PERSISTED
        assert result.status is ExtractionStatus.EMPTY

        row = await _get_terminal(session_factory, item_id=item.id)

        assert row is not None
        assert row.status is ExtractionStatus.EMPTY
        assert row.content is None
        assert row.content_hash is None
        assert row.title is None
        assert row.extraction_metadata == {}
        assert row.empty_reason == "EMPTY_TEXT"
        assert row.extractor_type is ExtractorType.TEXT
        assert row.extractor_version == 1
        assert row.error_code is None
        assert row.error_message is None
        assert item.content_hash == normalize("").content_hash
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_redelivery_returns_already_exists(
    session_factory: SessionFactory,
) -> None:
    item = await _create_item(session_factory, content="Delivered twice")

    try:
        before = await _snapshot(session_factory, item_id=item.id)

        async with session_factory() as session:
            first = await ContentExtractionService(session).extract_for_item(item.id)
        async with session_factory() as session:
            second = await ContentExtractionService(session).extract_for_item(item.id)

        assert first.outcome is ContentExtractionOutcome.PERSISTED
        assert first.status is ExtractionStatus.SUCCESS
        assert second.outcome is ContentExtractionOutcome.ALREADY_EXISTS
        assert second.status is ExtractionStatus.SUCCESS
        assert await _count_extractions(session_factory, item_id=item.id) == 1
        assert await _snapshot(session_factory, item_id=item.id) == before
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_links_are_persisted_in_metadata(
    session_factory: SessionFactory,
) -> None:
    url = "https://example.com/notes?q=1"
    item = await _create_item(session_factory, content=f"Read {url} today")

    try:
        async with session_factory() as session:
            result = await ContentExtractionService(session).extract_for_item(item.id)

        assert result.outcome is ContentExtractionOutcome.PERSISTED

        row = await _get_terminal(session_factory, item_id=item.id)

        assert row is not None
        assert row.extraction_metadata["links"] == [url]
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_terminal_error_persists_failed_row_and_raises_permanent(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _raise_terminal(
        self: TextExtractor,
        source: TextInput,
    ) -> NoReturn:
        raise TerminalExtractionError("TEST_TERMINAL", "boom")

    monkeypatch.setattr(TextExtractor, "extract", _raise_terminal)
    item = await _create_item(session_factory, content="will fail")

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert exc_info.value.code == "TEST_TERMINAL"

        rows = await _rows(session_factory, item_id=item.id)

        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.extractor_type is ExtractorType.TEXT
        assert row.extractor_version == 1
        assert row.error_code == "TEST_TERMINAL"
        assert row.error_message == "boom"
        assert row.content is None
        assert row.content_hash is None
        assert row.empty_reason is None
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_retryable_error_persists_failed_row_and_reraises(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _raise_retryable(
        self: TextExtractor,
        source: TextInput,
    ) -> NoReturn:
        raise RetryableExtractionError("TEST_RETRY", "later")

    monkeypatch.setattr(TextExtractor, "extract", _raise_retryable)
    item = await _create_item(session_factory, content="will retry")

    try:
        with pytest.raises(RetryableExtractionError) as exc_info:
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert not isinstance(exc_info.value, PermanentOutboxError)
        assert exc_info.value.code == "TEST_RETRY"

        rows = await _rows(session_factory, item_id=item.id)

        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.error_code == "TEST_RETRY"
        assert row.error_message == "later"
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_base_extraction_error_persists_failed_row_and_reraises(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _raise_base(
        self: TextExtractor,
        source: TextInput,
    ) -> NoReturn:
        raise ExtractionError("TEST_BASE", "base failure")

    monkeypatch.setattr(TextExtractor, "extract", _raise_base)
    item = await _create_item(session_factory, content="will fail")

    try:
        with pytest.raises(ExtractionError) as exc_info:
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert not isinstance(exc_info.value, PermanentOutboxError)

        rows = await _rows(session_factory, item_id=item.id)

        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.error_code == "TEST_BASE"
        assert row.error_message == "base failure"
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_unexpected_exception_persists_no_row(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _raise_unexpected(
        self: TextExtractor,
        source: TextInput,
    ) -> NoReturn:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(TextExtractor, "extract", _raise_unexpected)
    item = await _create_item(session_factory, content="will explode")

    try:
        with pytest.raises(RuntimeError, match="kaboom"):
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert await _count_extractions(session_factory, item_id=item.id) == 0
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_cancellation_persists_no_row(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _cancel(
        self: TextExtractor,
        source: TextInput,
    ) -> NoReturn:
        raise asyncio.CancelledError

    monkeypatch.setattr(TextExtractor, "extract", _cancel)
    item = await _create_item(session_factory, content="will cancel")

    try:
        with pytest.raises(asyncio.CancelledError):
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert await _count_extractions(session_factory, item_id=item.id) == 0
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


@pytest.mark.parametrize(
    "source_type",
    [
        KnowledgeSourceType.AUDIO,
    ],
)
async def test_unsupported_source_types_fail_terminally(
    session_factory: SessionFactory,
    source_type: KnowledgeSourceType,
) -> None:
    item = await _create_item(
        session_factory,
        source_type=source_type,
        content="opaque source payload",
        title="Unsupported",
    )

    try:
        with pytest.raises(PermanentOutboxError) as exc_info:
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert exc_info.value.code == "UNSUPPORTED_SOURCE_TYPE"

        rows = await _rows(session_factory, item_id=item.id)

        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.extractor_type is None
        assert row.extractor_version is None
        assert row.error_code == "UNSUPPORTED_SOURCE_TYPE"
        assert row.error_message is not None
        assert source_type.value in row.error_message
        assert row.content is None
        assert row.content_hash is None
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_url_source_dispatches_to_web_extractor(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://example.com/page"
    raw_content = "  Page   body "
    extractor = _FakeWebExtractor(
        result=ExtractionResult(
            content=raw_content,
            title="Page title",
            metadata={"author": "Tester"},
        )
    )
    monkeypatch.setitem(
        content_extraction_module._EXTRACTORS,
        KnowledgeSourceType.URL,
        extractor,
    )
    item = await _create_item(
        session_factory,
        source_type=KnowledgeSourceType.URL,
        content=url,
        title=None,
    )

    try:
        before = await _snapshot(session_factory, item_id=item.id)

        async with session_factory() as session:
            result = await ContentExtractionService(session).extract_for_item(item.id)

        assert result.outcome is ContentExtractionOutcome.PERSISTED
        assert result.status is ExtractionStatus.SUCCESS
        assert extractor.inputs == [WebPageInput(url=url)]

        row = await _get_terminal(
            session_factory,
            item_id=item.id,
            extractor_type=ExtractorType.WEB_PAGE,
        )

        assert row is not None
        normalized = normalize(raw_content)
        assert row.status is ExtractionStatus.SUCCESS
        assert row.extractor_type is ExtractorType.WEB_PAGE
        assert row.extractor_version == 1
        assert row.content == normalized.content
        assert row.content_hash == normalized.content_hash
        assert row.title == "Page title"
        assert row.extraction_metadata == {"author": "Tester"}
        assert row.empty_reason is None
        assert await _snapshot(session_factory, item_id=item.id) == before
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_blocked_url_fails_terminally_with_real_web_extractor(
    session_factory: SessionFactory,
) -> None:
    item = await _create_item(
        session_factory,
        source_type=KnowledgeSourceType.URL,
        content="http://localhost/",
        title=None,
    )

    try:
        before = await _snapshot(session_factory, item_id=item.id)

        # validate_url rejects the blocked host synchronously, before any DNS.
        with pytest.raises(PermanentOutboxError) as exc_info:
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert exc_info.value.code == WEB_HOST_BLOCKED

        rows = await _rows(session_factory, item_id=item.id)

        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.extractor_type is ExtractorType.WEB_PAGE
        assert row.extractor_version == 1
        assert row.error_code == WEB_HOST_BLOCKED
        assert row.content is None
        assert row.content_hash is None
        assert row.empty_reason is None
        assert await _snapshot(session_factory, item_id=item.id) == before
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_url_retryable_error_persists_failed_row_and_reraises(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extractor = _FakeWebExtractor(error=RetryableExtractionError("WEB_CONNECT_ERROR", "later"))
    monkeypatch.setitem(
        content_extraction_module._EXTRACTORS,
        KnowledgeSourceType.URL,
        extractor,
    )
    item = await _create_item(
        session_factory,
        source_type=KnowledgeSourceType.URL,
        content="https://example.com/retry",
        title=None,
    )

    try:
        with pytest.raises(RetryableExtractionError) as exc_info:
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert not isinstance(exc_info.value, PermanentOutboxError)
        assert exc_info.value.code == "WEB_CONNECT_ERROR"
        assert extractor.inputs == [WebPageInput(url="https://example.com/retry")]

        rows = await _rows(session_factory, item_id=item.id)

        assert len(rows) == 1
        row = rows[0]
        assert row.status is ExtractionStatus.FAILED
        assert row.extractor_type is ExtractorType.WEB_PAGE
        assert row.extractor_version == 1
        assert row.error_code == "WEB_CONNECT_ERROR"
        assert row.error_message == "later"
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_url_already_exists_short_circuits_without_calling_extractor(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extractor = _FakeWebExtractor(
        result=ExtractionResult(content="Page body", title=None, metadata={})
    )
    monkeypatch.setitem(
        content_extraction_module._EXTRACTORS,
        KnowledgeSourceType.URL,
        extractor,
    )
    item = await _create_item(
        session_factory,
        source_type=KnowledgeSourceType.URL,
        content="https://example.com/page",
        title=None,
    )

    try:
        async with session_factory() as session:
            first = await ContentExtractionService(session).extract_for_item(item.id)
        async with session_factory() as session:
            second = await ContentExtractionService(session).extract_for_item(item.id)

        assert first.outcome is ContentExtractionOutcome.PERSISTED
        assert first.status is ExtractionStatus.SUCCESS
        assert second.outcome is ContentExtractionOutcome.ALREADY_EXISTS
        assert second.status is ExtractionStatus.SUCCESS
        assert len(extractor.inputs) == 1
        assert await _count_extractions(session_factory, item_id=item.id) == 1
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_missing_item_returns_item_missing(
    session_factory: SessionFactory,
) -> None:
    missing_id = uuid.uuid4()

    async with session_factory() as session:
        result = await ContentExtractionService(session).extract_for_item(missing_id)

    assert result.outcome is ContentExtractionOutcome.ITEM_MISSING
    assert result.status is None
    assert await _count_extractions(session_factory, item_id=missing_id) == 0


async def test_extraction_runs_without_an_open_transaction(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = _real_session_factory(engine)
    item = await _create_item(session_factory, content="Transaction   free")
    original_extract = TextExtractor.extract
    observed_in_transaction: list[bool] = []

    try:
        async with session_factory() as session:

            async def _checked_extract(
                self: TextExtractor,
                source: TextInput,
            ) -> ExtractionResult | EmptyExtractionResult:
                observed_in_transaction.append(session.in_transaction())
                return await original_extract(self, source)

            monkeypatch.setattr(TextExtractor, "extract", _checked_extract)

            result = await ContentExtractionService(session).extract_for_item(item.id)

        assert observed_in_transaction == [False]
        assert result.outcome is ContentExtractionOutcome.PERSISTED
        assert result.status is ExtractionStatus.SUCCESS
        assert await _count_extractions(session_factory, item_id=item.id) == 1
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_terminal_persistence_failure_rolls_back(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = await _create_item(session_factory, content="terminal rollback")
    original_create = ContentExtractionRepository.create_terminal_if_absent

    async def _failing_create(
        self: ContentExtractionRepository,
        **kwargs: Any,
    ) -> ContentExtraction | None:
        await original_create(self, **kwargs)
        raise RuntimeError("terminal insert failed")

    monkeypatch.setattr(
        ContentExtractionRepository,
        "create_terminal_if_absent",
        _failing_create,
    )

    try:
        with pytest.raises(RuntimeError, match="terminal insert failed"):
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert await _count_extractions(session_factory, item_id=item.id) == 0
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_failure_persistence_failure_rolls_back(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _raise_terminal(
        self: TextExtractor,
        source: TextInput,
    ) -> NoReturn:
        raise TerminalExtractionError("TEST_TERMINAL", "boom")

    item = await _create_item(session_factory, content="failure rollback")
    original_create = ContentExtractionRepository.create_failed

    async def _failing_create(
        self: ContentExtractionRepository,
        **kwargs: Any,
    ) -> ContentExtraction:
        await original_create(self, **kwargs)
        raise RuntimeError("failure insert failed")

    monkeypatch.setattr(TextExtractor, "extract", _raise_terminal)
    monkeypatch.setattr(
        ContentExtractionRepository,
        "create_failed",
        _failing_create,
    )

    try:
        with pytest.raises(RuntimeError, match="failure insert failed"):
            async with session_factory() as session:
                await ContentExtractionService(session).extract_for_item(item.id)

        assert await _count_extractions(session_factory, item_id=item.id) == 0
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_concurrent_duplicate_extraction_creates_one_row(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = _real_session_factory(engine)
    item = await _create_item(session_factory, content="Race   text")
    barrier = asyncio.Barrier(2)
    original_create = ContentExtractionRepository.create_terminal_if_absent

    async def _raced_create(
        self: ContentExtractionRepository,
        **kwargs: Any,
    ) -> ContentExtraction | None:
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return await original_create(self, **kwargs)

    monkeypatch.setattr(
        ContentExtractionRepository,
        "create_terminal_if_absent",
        _raced_create,
    )

    async def _call() -> ContentExtractionResult:
        async with session_factory() as session:
            return await ContentExtractionService(session).extract_for_item(item.id)

    try:
        first, second = await asyncio.gather(_call(), _call())

        assert {first.outcome, second.outcome} == {
            ContentExtractionOutcome.PERSISTED,
            ContentExtractionOutcome.ALREADY_EXISTS,
        }
        assert first.status is ExtractionStatus.SUCCESS
        assert second.status is ExtractionStatus.SUCCESS
        assert await _count_extractions(session_factory, item_id=item.id) == 1
        async with session_factory() as session:
            extraction = await session.scalar(
                select(ContentExtraction).where(ContentExtraction.knowledge_item_id == item.id)
            )
            chunking_events = list(
                (
                    await session.scalars(
                        select(OutboxEvent).where(
                            OutboxEvent.event_type == CHUNKING_REQUESTED_EVENT_TYPE
                        )
                    )
                ).all()
            )
        assert extraction is not None
        assert len(chunking_events) == 1
        assert chunking_events[0].aggregate_id == extraction.id
    finally:
        await _cleanup(session_factory, user_id=item.user_id)


async def test_knowledge_item_content_and_status_are_never_mutated(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    success_item = await _create_item(
        session_factory,
        content="  Keep   me ",
        title="Keep",
    )
    empty_item = await _create_item(session_factory, content="", title="Empty")
    failure_item = await _create_item(session_factory, content="Will fail", title="Fail")

    try:
        success_before = await _snapshot(session_factory, item_id=success_item.id)
        empty_before = await _snapshot(session_factory, item_id=empty_item.id)
        failure_before = await _snapshot(session_factory, item_id=failure_item.id)

        async with session_factory() as session:
            success_result = await ContentExtractionService(session).extract_for_item(
                success_item.id
            )
        async with session_factory() as session:
            empty_result = await ContentExtractionService(session).extract_for_item(empty_item.id)

        async def _raise_terminal(
            self: TextExtractor,
            source: TextInput,
        ) -> NoReturn:
            raise TerminalExtractionError("TEST_TERMINAL", "boom")

        with monkeypatch.context() as patch:
            patch.setattr(TextExtractor, "extract", _raise_terminal)

            with pytest.raises(PermanentOutboxError):
                async with session_factory() as session:
                    await ContentExtractionService(session).extract_for_item(failure_item.id)

        assert success_result.outcome is ContentExtractionOutcome.PERSISTED
        assert empty_result.outcome is ContentExtractionOutcome.PERSISTED

        assert await _snapshot(session_factory, item_id=success_item.id) == success_before
        assert await _snapshot(session_factory, item_id=empty_item.id) == empty_before
        assert await _snapshot(session_factory, item_id=failure_item.id) == failure_before
    finally:
        for item in (success_item, empty_item, failure_item):
            await _cleanup(session_factory, user_id=item.user_id)
