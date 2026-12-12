import asyncio
import uuid
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content import normalize
from memory_vault.models.content_extraction import ContentExtraction
from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent, OutboxEventStatus
from memory_vault.models.saved_message import SavedMessage
from memory_vault.models.user import User
from memory_vault.repositories.knowledge_items import KnowledgeItemRepository
from memory_vault.repositories.outbox import OutboxRepository
from memory_vault.schemas.messages import TelegramMessageCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.content_extraction import (
    EXTRACTION_REQUESTED_EVENT_TYPE,
    KNOWLEDGE_ITEM_AGGREGATE_TYPE,
)
from memory_vault.services.knowledge_items import (
    KnowledgeItemCreationResult,
    KnowledgeItemOutcome,
    KnowledgeItemService,
    KnowledgeSourceInput,
)
from memory_vault.services.saved_messages import SavedMessageService
from memory_vault.services.users import UserService

SessionFactory = async_sessionmaker[AsyncSession]


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


async def _save_message(session_factory: SessionFactory, *, text: str) -> SavedMessage:
    telegram_id = _unique_telegram_id()
    data = TelegramMessageCreate(
        telegram_update_id=telegram_id,
        telegram_chat_id=telegram_id,
        telegram_message_id=telegram_id,
        text=text,
        message_date=datetime(2026, 11, 27, 9, 0, tzinfo=UTC),
        user=TelegramUserCreate(
            telegram_user_id=_unique_telegram_id(),
            first_name="Alice",
        ),
    )

    async with session_factory() as session:
        message = await SavedMessageService(session).save_incoming_message(data)

    assert message is not None

    return message


async def _count_knowledge_items(session_factory: SessionFactory, *, source_id: uuid.UUID) -> int:
    async with session_factory() as session:
        total = await session.scalar(
            select(func.count())
            .select_from(KnowledgeItem)
            .where(KnowledgeItem.source_id == source_id)
        )

    return int(total or 0)


async def _extraction_events_for(
    session_factory: SessionFactory,
    *,
    item_id: uuid.UUID,
) -> list[OutboxEvent]:
    async with session_factory() as session:
        events = await session.scalars(
            select(OutboxEvent).where(
                OutboxEvent.event_type == EXTRACTION_REQUESTED_EVENT_TYPE,
                OutboxEvent.aggregate_id == item_id,
            )
        )

        return list(events.all())


async def _count_extraction_events(session_factory: SessionFactory) -> int:
    async with session_factory() as session:
        total = await session.scalar(
            select(func.count())
            .select_from(OutboxEvent)
            .where(OutboxEvent.event_type == EXTRACTION_REQUESTED_EVENT_TYPE)
        )

    return int(total or 0)


async def _cleanup(session_factory: SessionFactory, messages: list[SavedMessage]) -> None:
    async with session_factory() as session:
        message_ids = [message.id for message in messages]

        if message_ids:
            item_ids = list(
                (
                    await session.scalars(
                        select(KnowledgeItem.id).where(KnowledgeItem.source_id.in_(message_ids))
                    )
                ).all()
            )

            if item_ids:
                await session.execute(
                    delete(ContentExtraction).where(
                        ContentExtraction.knowledge_item_id.in_(item_ids)
                    )
                )
                await session.execute(
                    delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(item_ids))
                )

            await session.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(message_ids))
            )
            await session.execute(
                delete(KnowledgeItem).where(KnowledgeItem.source_id.in_(message_ids))
            )
            await session.execute(delete(SavedMessage).where(SavedMessage.id.in_(message_ids)))

        user_ids = [message.user_id for message in messages]

        if user_ids:
            await session.execute(delete(User).where(User.id.in_(user_ids)))

        await session.commit()


async def test_normal_text_creates_item(session_factory: SessionFactory) -> None:
    message = await _save_message(session_factory, text="Remember   the milk")

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is KnowledgeItemOutcome.CREATED
        assert result.item is not None

        normalized = normalize(message.text)

        async with session_factory() as session:
            stored = await session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == message.id)
            )

        assert stored is not None
        assert stored.id == result.item.id
        assert stored.content == "Remember the milk"
        assert stored.content_hash == normalized.content_hash
        assert stored.content_hash == sha256(stored.content.encode()).hexdigest()
        assert stored.user_id == message.user_id
        assert stored.source_type == KnowledgeSourceType.TELEGRAM_MESSAGE
        assert stored.source_id == message.id
        assert stored.status == KnowledgeItemStatus.PENDING
        assert stored.title is None

        async with session_factory() as session:
            stored_message = await session.get(SavedMessage, message.id)

        assert stored_message is not None
        assert stored_message.text == "Remember   the milk"
    finally:
        await _cleanup(session_factory, [message])


async def test_telegram_creation_enqueues_extraction_event(
    session_factory: SessionFactory,
) -> None:
    message = await _save_message(session_factory, text="remember   the milk")

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is KnowledgeItemOutcome.CREATED
        assert result.item is not None

        events = await _extraction_events_for(session_factory, item_id=result.item.id)

        assert len(events) == 1
        event = events[0]
        assert event.event_type == "extraction.requested"
        assert event.event_type == EXTRACTION_REQUESTED_EVENT_TYPE
        assert event.aggregate_type == "knowledge_item"
        assert event.aggregate_type == KNOWLEDGE_ITEM_AGGREGATE_TYPE
        assert event.aggregate_id == result.item.id
        assert event.payload == {"knowledge_item_id": str(result.item.id)}
        assert event.status is OutboxEventStatus.PENDING
    finally:
        await _cleanup(session_factory, [message])


async def test_reprocessing_does_not_enqueue_second_extraction_event(
    session_factory: SessionFactory,
) -> None:
    message = await _save_message(session_factory, text="remember this")

    try:
        async with session_factory() as session:
            first = await KnowledgeItemService(session).create_from_saved_message(message.id)
        async with session_factory() as session:
            second = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert first.outcome is KnowledgeItemOutcome.CREATED
        assert first.item is not None
        assert second.outcome is KnowledgeItemOutcome.ALREADY_EXISTS
        assert second.item is not None
        assert second.item.id == first.item.id

        assert await _count_knowledge_items(session_factory, source_id=message.id) == 1
        events = await _extraction_events_for(session_factory, item_id=first.item.id)
        assert len(events) == 1
    finally:
        await _cleanup(session_factory, [message])


async def test_empty_content_does_not_enqueue_extraction_event(
    session_factory: SessionFactory,
) -> None:
    message = await _save_message(session_factory, text="   \t\n  ")

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is KnowledgeItemOutcome.EMPTY_CONTENT
        assert result.item is None
        assert await _count_knowledge_items(session_factory, source_id=message.id) == 0
        assert await _count_extraction_events(session_factory) == 0
    finally:
        await _cleanup(session_factory, [message])


async def test_missing_message_does_not_enqueue_extraction_event(
    session_factory: SessionFactory,
) -> None:
    message_id = uuid.uuid4()

    async with session_factory() as session:
        result = await KnowledgeItemService(session).create_from_saved_message(message_id)

    assert result.outcome is KnowledgeItemOutcome.MESSAGE_MISSING
    assert result.item is None
    assert await _count_knowledge_items(session_factory, source_id=message_id) == 0
    assert await _count_extraction_events(session_factory) == 0


async def test_empty_message_is_skipped(session_factory: SessionFactory) -> None:
    message = await _save_message(session_factory, text="   \t\n  ")

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is KnowledgeItemOutcome.EMPTY_CONTENT
        assert result.item is None
        assert await _count_knowledge_items(session_factory, source_id=message.id) == 0
    finally:
        await _cleanup(session_factory, [message])


async def test_multi_paragraph_text_is_preserved(session_factory: SessionFactory) -> None:
    text = "First paragraph.\n\n\n\nSecond   paragraph.\n\nThird."
    message = await _save_message(session_factory, text=text)

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is KnowledgeItemOutcome.CREATED

        normalized = normalize(text)

        async with session_factory() as session:
            stored = await session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == message.id)
            )

        assert stored is not None
        assert stored.content == "First paragraph.\n\nSecond paragraph.\n\nThird."
        assert stored.content_hash == normalized.content_hash
        assert await _count_knowledge_items(session_factory, source_id=message.id) == 1
    finally:
        await _cleanup(session_factory, [message])


async def test_reprocessing_returns_existing_item(session_factory: SessionFactory) -> None:
    message = await _save_message(session_factory, text="remember this")

    try:
        async with session_factory() as session:
            first = await KnowledgeItemService(session).create_from_saved_message(message.id)
        async with session_factory() as session:
            second = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert first.outcome is KnowledgeItemOutcome.CREATED
        assert first.item is not None
        assert second.outcome is KnowledgeItemOutcome.ALREADY_EXISTS
        assert second.item is not None
        assert second.item.id == first.item.id
        assert await _count_knowledge_items(session_factory, source_id=message.id) == 1
    finally:
        await _cleanup(session_factory, [message])


async def test_concurrent_processing_creates_one_item(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    message = await _save_message(session_factory, text="remember this")
    barrier = asyncio.Barrier(2)

    async def raced_create(
        self: KnowledgeItemRepository,
        **kwargs: Any,
    ) -> KnowledgeItem | None:
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return await original_create(self, **kwargs)

    original_create = KnowledgeItemRepository.create_if_absent
    monkeypatch.setattr(KnowledgeItemRepository, "create_if_absent", raced_create)

    async def _call() -> KnowledgeItemCreationResult:
        async with session_factory() as session:
            return await KnowledgeItemService(session).create_from_saved_message(message.id)

    try:
        first, second = await asyncio.gather(
            _call(),
            _call(),
            return_exceptions=True,
        )

        assert not isinstance(first, BaseException)
        assert not isinstance(second, BaseException)

        assert barrier.parties == 2
        assert barrier.n_waiting == 0

        outcomes = {first.outcome, second.outcome}
        assert outcomes == {KnowledgeItemOutcome.CREATED, KnowledgeItemOutcome.ALREADY_EXISTS}

        assert first.item is not None
        assert second.item is not None
        assert first.item.id == second.item.id

        assert await _count_knowledge_items(session_factory, source_id=message.id) == 1

        events = await _extraction_events_for(session_factory, item_id=first.item.id)
        assert len(events) == 1
    finally:
        await _cleanup(session_factory, [message])


async def test_check_then_insert_race_is_resolved_by_conflict(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = await _save_message(session_factory, text="remember this")

    try:
        async with session_factory() as session:
            first = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert first.outcome is KnowledgeItemOutcome.CREATED
        assert first.item is not None

        original_get = KnowledgeItemRepository.get_by_source
        calls = 0

        async def race_get(
            self: KnowledgeItemRepository, *, user_id: Any, source_type: Any, source_id: Any
        ):
            nonlocal calls
            calls += 1
            if calls == 1:
                return None
            return await original_get(
                self, user_id=user_id, source_type=source_type, source_id=source_id
            )

        monkeypatch.setattr(KnowledgeItemRepository, "get_by_source", race_get)

        async with session_factory() as session:
            second = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert second.outcome is KnowledgeItemOutcome.ALREADY_EXISTS
        assert second.item is not None
        assert second.item.id == first.item.id
        assert await _count_knowledge_items(session_factory, source_id=message.id) == 1
    finally:
        await _cleanup(session_factory, [message])


async def test_rollback_on_insert_failure(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    message = await _save_message(session_factory, text="remember this")

    original_create = KnowledgeItemRepository.create_if_absent

    async def failing_create(self: KnowledgeItemRepository, **kwargs: Any) -> KnowledgeItem | None:
        await original_create(self, **kwargs)
        raise RuntimeError("knowledge insert failed")

    monkeypatch.setattr(KnowledgeItemRepository, "create_if_absent", failing_create)

    try:
        with pytest.raises(RuntimeError, match="knowledge insert failed"):
            async with session_factory() as session:
                await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert await _count_knowledge_items(session_factory, source_id=message.id) == 0

        async with session_factory() as session:
            stored = await session.get(SavedMessage, message.id)

        assert stored is not None
    finally:
        await _cleanup(session_factory, [message])


async def test_extraction_event_failure_rolls_back_item(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = await _save_message(session_factory, text="remember this")

    async def failing_outbox_create(self: OutboxRepository, **kwargs: Any) -> OutboxEvent:
        raise RuntimeError("extraction event insert failed")

    monkeypatch.setattr(OutboxRepository, "create", failing_outbox_create)

    try:
        with pytest.raises(RuntimeError, match="extraction event insert failed"):
            async with session_factory() as session:
                await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert await _count_knowledge_items(session_factory, source_id=message.id) == 0
        assert await _count_extraction_events(session_factory) == 0
    finally:
        await _cleanup(session_factory, [message])


async def test_identical_normalized_text_has_identical_hash(
    session_factory: SessionFactory,
) -> None:
    message_a = await _save_message(session_factory, text="a  b")
    message_b = await _save_message(session_factory, text="a b")

    try:
        async with session_factory() as session:
            result_a = await KnowledgeItemService(session).create_from_saved_message(message_a.id)
        async with session_factory() as session:
            result_b = await KnowledgeItemService(session).create_from_saved_message(message_b.id)

        assert result_a.outcome is KnowledgeItemOutcome.CREATED
        assert result_b.outcome is KnowledgeItemOutcome.CREATED
        assert result_a.item is not None
        assert result_b.item is not None

        assert result_a.item.content_hash == result_b.item.content_hash
        assert result_a.item.content == "a b"
        assert result_b.item.content == "a b"

        # Leading-indent rule: a leading space is preserved, so the hash
        # differs. This documents the rule.
        assert normalize(" a b ").content == " a b"
        assert normalize(" a b ").content != normalize("a  b").content
    finally:
        await _cleanup(session_factory, [message_a, message_b])


async def test_missing_saved_message_returns_message_missing(
    session_factory: SessionFactory,
) -> None:
    message_id = uuid.uuid4()

    async with session_factory() as session:
        result = await KnowledgeItemService(session).create_from_saved_message(message_id)

    assert result.outcome is KnowledgeItemOutcome.MESSAGE_MISSING
    assert result.item is None
    assert await _count_knowledge_items(session_factory, source_id=message_id) == 0


async def test_existing_item_is_not_overwritten(
    session_factory: SessionFactory,
) -> None:
    message = await _save_message(session_factory, text="remember this")

    try:
        async with session_factory() as session:
            repo = KnowledgeItemRepository(session)
            original = await repo.create_if_absent(
                user_id=message.user_id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
                content="different content",
                content_hash=sha256(b"different content").hexdigest(),
            )
            await session.commit()

        assert original is not None

        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is KnowledgeItemOutcome.ALREADY_EXISTS
        assert result.item is not None

        async with session_factory() as session:
            stored = await session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == message.id)
            )

        assert stored is not None
        assert stored.content == "different content"
        assert stored.content_hash == sha256(b"different content").hexdigest()
        assert await _count_knowledge_items(session_factory, source_id=message.id) == 1
    finally:
        await _cleanup(session_factory, [message])


async def test_created_item_is_committed_and_visible_from_another_connection(
    engine: AsyncEngine,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    message = await _save_message(session_factory, text="remember this")

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is KnowledgeItemOutcome.CREATED
        assert result.item is not None

        # Read the item back through a separate session on a different connection,
        # relying on the committed transaction rather than a savepoint.
        async with session_factory() as reader_session:
            stored = await reader_session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == message.id)
            )

        assert stored is not None
        assert stored.id == result.item.id
        assert stored.content == "remember this"
        assert stored.content_hash == result.item.content_hash
        assert stored.source_type == KnowledgeSourceType.TELEGRAM_MESSAGE
        assert stored.source_id == message.id
        assert stored.user_id == message.user_id
        assert await _count_knowledge_items(session_factory, source_id=message.id) == 1
    finally:
        await _cleanup(session_factory, [message])


async def _register_bare_user(session_factory: SessionFactory) -> User:
    data = TelegramUserCreate(
        telegram_user_id=_unique_telegram_id(),
        first_name="Bob",
    )

    async with session_factory() as session:
        user = await UserService(session).register(data)

    return user


async def test_create_from_source_without_telegram_row(session_factory: SessionFactory) -> None:
    user = await _register_bare_user(session_factory)
    source_id = uuid.uuid4()

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_source(
                KnowledgeSourceInput(
                    user_id=user.id,
                    source_type=KnowledgeSourceType.URL,
                    source_id=source_id,
                    text="some   text",
                )
            )

        assert result.outcome is KnowledgeItemOutcome.CREATED
        assert result.item is not None

        normalized = normalize("some   text")

        async with session_factory() as session:
            stored = await session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == source_id)
            )

        assert stored is not None
        assert stored.user_id == user.id
        assert stored.source_type == KnowledgeSourceType.URL
        assert stored.source_id == source_id
        assert stored.content == normalized.content
        assert stored.content_hash == normalized.content_hash
        assert stored.status == KnowledgeItemStatus.PENDING
    finally:
        async with session_factory() as session:
            await session.execute(delete(KnowledgeItem).where(KnowledgeItem.source_id == source_id))
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()


async def test_create_from_source_is_idempotent(session_factory: SessionFactory) -> None:
    user = await _register_bare_user(session_factory)
    source_id = uuid.uuid4()

    source = KnowledgeSourceInput(
        user_id=user.id,
        source_type=KnowledgeSourceType.PDF,
        source_id=source_id,
        text="idempotent text",
        title="First title",
    )

    try:
        async with session_factory() as session:
            first = await KnowledgeItemService(session).create_from_source(source)
        async with session_factory() as session:
            second = await KnowledgeItemService(session).create_from_source(
                KnowledgeSourceInput(
                    user_id=user.id,
                    source_type=KnowledgeSourceType.PDF,
                    source_id=source_id,
                    text="idempotent text",
                    title="Second title",
                )
            )

        assert first.outcome is KnowledgeItemOutcome.CREATED
        assert first.item is not None
        assert first.item.title == "First title"
        assert second.outcome is KnowledgeItemOutcome.ALREADY_EXISTS
        assert second.item is not None
        assert second.item.id == first.item.id

        async with session_factory() as session:
            stored = await session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == source_id)
            )

        assert stored is not None
        assert stored.title == "First title"

        assert await _count_knowledge_items(session_factory, source_id=source_id) == 1
    finally:
        async with session_factory() as session:
            await session.execute(delete(KnowledgeItem).where(KnowledgeItem.source_id == source_id))
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()


async def test_create_from_source_empty_content(session_factory: SessionFactory) -> None:
    user = await _register_bare_user(session_factory)
    source_id = uuid.uuid4()

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_source(
                KnowledgeSourceInput(
                    user_id=user.id,
                    source_type=KnowledgeSourceType.AUDIO,
                    source_id=source_id,
                    text="   \t\n  ",
                )
            )

        assert result.outcome is KnowledgeItemOutcome.EMPTY_CONTENT
        assert result.item is None
        assert await _count_knowledge_items(session_factory, source_id=source_id) == 0
    finally:
        async with session_factory() as session:
            await session.execute(delete(KnowledgeItem).where(KnowledgeItem.source_id == source_id))
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()


async def test_create_from_source_cross_tenant_allows_same_source(
    session_factory: SessionFactory,
) -> None:
    user_a = await _register_bare_user(session_factory)
    user_b = await _register_bare_user(session_factory)
    source_id = uuid.uuid4()

    try:
        async with session_factory() as session:
            result_a = await KnowledgeItemService(session).create_from_source(
                KnowledgeSourceInput(
                    user_id=user_a.id,
                    source_type=KnowledgeSourceType.URL,
                    source_id=source_id,
                    text="tenant a text",
                )
            )
        async with session_factory() as session:
            result_b = await KnowledgeItemService(session).create_from_source(
                KnowledgeSourceInput(
                    user_id=user_b.id,
                    source_type=KnowledgeSourceType.URL,
                    source_id=source_id,
                    text="tenant b text",
                )
            )

        assert result_a.outcome is KnowledgeItemOutcome.CREATED
        assert result_b.outcome is KnowledgeItemOutcome.CREATED
        assert result_a.item is not None
        assert result_b.item is not None
        assert result_a.item.id != result_b.item.id

        assert await _count_knowledge_items(session_factory, source_id=source_id) == 2
    finally:
        async with session_factory() as session:
            await session.execute(delete(KnowledgeItem).where(KnowledgeItem.source_id == source_id))
            await session.execute(delete(User).where(User.id.in_([user_a.id, user_b.id])))
            await session.commit()


async def test_create_from_source_with_title_persists_it(session_factory: SessionFactory) -> None:
    user = await _register_bare_user(session_factory)
    source_id = uuid.uuid4()

    source = KnowledgeSourceInput(
        user_id=user.id,
        source_type=KnowledgeSourceType.URL,
        source_id=source_id,
        text="titled content",
        title="Chapter 1",
    )

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_source(source)

        assert result.outcome is KnowledgeItemOutcome.CREATED
        assert result.item is not None
        assert result.item.title == "Chapter 1"

        async with session_factory() as session:
            stored = await session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == source_id)
            )

        assert stored is not None
        assert stored.title == "Chapter 1"
    finally:
        async with session_factory() as session:
            await session.execute(delete(KnowledgeItem).where(KnowledgeItem.source_id == source_id))
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()


@pytest.mark.parametrize(
    "source_type",
    [
        KnowledgeSourceType.URL,
        KnowledgeSourceType.PDF,
        KnowledgeSourceType.AUDIO,
    ],
)
async def test_non_telegram_source_does_not_enqueue_extraction_event(
    session_factory: SessionFactory,
    source_type: KnowledgeSourceType,
) -> None:
    user = await _register_bare_user(session_factory)
    source_id = uuid.uuid4()

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_source(
                KnowledgeSourceInput(
                    user_id=user.id,
                    source_type=source_type,
                    source_id=source_id,
                    text="some   text",
                )
            )

        assert result.outcome is KnowledgeItemOutcome.CREATED
        assert result.item is not None
        assert result.item.source_type == source_type

        assert await _count_extraction_events(session_factory) == 0
        assert await _extraction_events_for(session_factory, item_id=result.item.id) == []
    finally:
        async with session_factory() as session:
            await session.execute(delete(KnowledgeItem).where(KnowledgeItem.source_id == source_id))
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()
