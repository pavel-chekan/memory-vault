"""Real-database tests for URL-only message ingestion into knowledge items."""

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from memory_vault.content import normalize
from memory_vault.content.urls import parse_url_only, url_source_id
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
)
from memory_vault.services.saved_messages import SavedMessageService

SessionFactory = async_sessionmaker[AsyncSession]


def _unique_telegram_id() -> int:
    return uuid.uuid4().int % (2**62)


async def _save_message(
    session_factory: SessionFactory,
    *,
    text: str,
    user: TelegramUserCreate | None = None,
    telegram_chat_id: int | None = None,
) -> SavedMessage:
    telegram_id = _unique_telegram_id()
    data = TelegramMessageCreate(
        telegram_update_id=telegram_id,
        telegram_chat_id=telegram_chat_id if telegram_chat_id is not None else telegram_id,
        telegram_message_id=telegram_id,
        text=text,
        message_date=datetime(2026, 11, 27, 9, 0, tzinfo=UTC),
        user=(
            user
            if user is not None
            else TelegramUserCreate(
                telegram_user_id=_unique_telegram_id(),
                first_name="Alice",
            )
        ),
    )

    async with session_factory() as session:
        message = await SavedMessageService(session).save_incoming_message(data)

    assert message is not None

    return message


async def _item_by_source(
    session_factory: SessionFactory,
    *,
    source_id: uuid.UUID,
) -> KnowledgeItem | None:
    async with session_factory() as session:
        return await session.scalar(
            select(KnowledgeItem).where(KnowledgeItem.source_id == source_id)
        )


async def _items_for_user(
    session_factory: SessionFactory,
    *,
    user_id: uuid.UUID,
) -> list[KnowledgeItem]:
    async with session_factory() as session:
        items = await session.scalars(select(KnowledgeItem).where(KnowledgeItem.user_id == user_id))

        return list(items.all())


async def _count_items_by_source(
    session_factory: SessionFactory,
    *,
    source_id: uuid.UUID,
) -> int:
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


def _assert_single_extraction_event(events: list[OutboxEvent], *, item_id: uuid.UUID) -> None:
    assert len(events) == 1
    event = events[0]
    assert event.event_type == EXTRACTION_REQUESTED_EVENT_TYPE
    assert event.aggregate_type == KNOWLEDGE_ITEM_AGGREGATE_TYPE
    assert event.aggregate_id == item_id
    assert event.payload == {"knowledge_item_id": str(item_id)}
    assert event.status is OutboxEventStatus.PENDING


async def _cleanup(session_factory: SessionFactory, messages: list[SavedMessage]) -> None:
    async with session_factory() as session:
        message_ids = [message.id for message in messages]
        user_ids = sorted({message.user_id for message in messages}, key=str)

        if user_ids:
            item_ids = list(
                (
                    await session.scalars(
                        select(KnowledgeItem.id).where(KnowledgeItem.user_id.in_(user_ids))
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

            await session.execute(delete(KnowledgeItem).where(KnowledgeItem.user_id.in_(user_ids)))

        if message_ids:
            await session.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(message_ids))
            )
            await session.execute(delete(SavedMessage).where(SavedMessage.id.in_(message_ids)))

        if user_ids:
            await session.execute(delete(User).where(User.id.in_(user_ids)))

        await session.commit()


async def test_url_only_message_creates_url_item_and_enqueues_extraction(
    session_factory: SessionFactory,
) -> None:
    message = await _save_message(session_factory, text="  HTTPS://Example.COM:443/a#frag  ")
    canonical = "https://example.com/a"

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is KnowledgeItemOutcome.CREATED
        assert result.item is not None

        expected_source_id = url_source_id(message.user_id, canonical)
        stored = await _item_by_source(session_factory, source_id=expected_source_id)

        assert stored is not None
        assert stored.id == result.item.id
        assert stored.user_id == message.user_id
        assert stored.source_type is KnowledgeSourceType.URL
        assert stored.source_id == expected_source_id
        assert stored.content == canonical
        assert stored.content_hash == normalize(canonical).content_hash
        assert stored.status is KnowledgeItemStatus.PENDING
        assert stored.title is None
        assert await _count_items_by_source(session_factory, source_id=message.id) == 0

        events = await _extraction_events_for(session_factory, item_id=stored.id)
        _assert_single_extraction_event(events, item_id=stored.id)
    finally:
        await _cleanup(session_factory, [message])


async def test_equivalent_url_messages_deduplicate_by_source_id(
    session_factory: SessionFactory,
) -> None:
    user = TelegramUserCreate(telegram_user_id=_unique_telegram_id(), first_name="Alice")
    chat_id = _unique_telegram_id()
    first_message = await _save_message(
        session_factory,
        text="HTTPS://Example.COM:443/a#frag",
        user=user,
        telegram_chat_id=chat_id,
    )
    second_message = await _save_message(
        session_factory,
        text="https://example.com/a",
        user=user,
        telegram_chat_id=chat_id,
    )

    assert first_message.id != second_message.id
    assert first_message.user_id == second_message.user_id

    try:
        async with session_factory() as session:
            first = await KnowledgeItemService(session).create_from_saved_message(first_message.id)
        async with session_factory() as session:
            second = await KnowledgeItemService(session).create_from_saved_message(
                second_message.id
            )

        assert first.outcome is KnowledgeItemOutcome.CREATED
        assert first.item is not None
        assert second.outcome is KnowledgeItemOutcome.ALREADY_EXISTS
        assert second.item is not None
        assert second.item.id == first.item.id

        items = await _items_for_user(session_factory, user_id=first_message.user_id)
        assert len(items) == 1
        assert items[0].id == first.item.id
        assert items[0].source_type is KnowledgeSourceType.URL

        events = await _extraction_events_for(session_factory, item_id=first.item.id)
        _assert_single_extraction_event(events, item_id=first.item.id)
    finally:
        await _cleanup(session_factory, [first_message, second_message])


async def test_same_url_for_different_users_creates_separate_items(
    session_factory: SessionFactory,
) -> None:
    message_a = await _save_message(session_factory, text="https://example.com/shared")
    message_b = await _save_message(session_factory, text="https://example.com/shared")
    canonical = "https://example.com/shared"

    try:
        async with session_factory() as session:
            first = await KnowledgeItemService(session).create_from_saved_message(message_a.id)
        async with session_factory() as session:
            second = await KnowledgeItemService(session).create_from_saved_message(message_b.id)

        assert first.outcome is KnowledgeItemOutcome.CREATED
        assert first.item is not None
        assert second.outcome is KnowledgeItemOutcome.CREATED
        assert second.item is not None
        assert first.item.id != second.item.id

        assert first.item.source_id == url_source_id(message_a.user_id, canonical)
        assert second.item.source_id == url_source_id(message_b.user_id, canonical)
        assert first.item.source_id != second.item.source_id

        first_events = await _extraction_events_for(session_factory, item_id=first.item.id)
        second_events = await _extraction_events_for(session_factory, item_id=second.item.id)
        _assert_single_extraction_event(first_events, item_id=first.item.id)
        _assert_single_extraction_event(second_events, item_id=second.item.id)
    finally:
        await _cleanup(session_factory, [message_a, message_b])


@pytest.mark.parametrize(
    ("text", "expected_outcome"),
    [
        ("remember https://example.com", KnowledgeItemOutcome.CREATED),
        ("https://a.example https://b.example", KnowledgeItemOutcome.CREATED),
        ("ftp://example.com/", KnowledgeItemOutcome.CREATED),
        ("   \t\n  ", KnowledgeItemOutcome.EMPTY_CONTENT),
    ],
)
async def test_non_url_texts_keep_telegram_message_behavior(
    session_factory: SessionFactory,
    text: str,
    expected_outcome: KnowledgeItemOutcome,
) -> None:
    message = await _save_message(session_factory, text=text)

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is expected_outcome

        if expected_outcome is KnowledgeItemOutcome.EMPTY_CONTENT:
            assert result.item is None
            assert await _items_for_user(session_factory, user_id=message.user_id) == []
            return

        assert result.item is not None
        items = await _items_for_user(session_factory, user_id=message.user_id)
        assert len(items) == 1
        item = items[0]
        assert item.source_type is KnowledgeSourceType.TELEGRAM_MESSAGE
        assert item.source_id == message.id
        assert item.content == normalize(text).content
        assert item.content_hash == normalize(text).content_hash

        events = await _extraction_events_for(session_factory, item_id=item.id)
        _assert_single_extraction_event(events, item_id=item.id)
    finally:
        await _cleanup(session_factory, [message])


@pytest.mark.parametrize("url", ["http://localhost/", "http://169.254.169.254/"])
async def test_blocked_urls_are_persisted_at_ingestion(
    session_factory: SessionFactory,
    url: str,
) -> None:
    message = await _save_message(session_factory, text=url)

    try:
        async with session_factory() as session:
            result = await KnowledgeItemService(session).create_from_saved_message(message.id)

        assert result.outcome is KnowledgeItemOutcome.CREATED
        assert result.item is not None

        canonical = parse_url_only(url)
        assert canonical == url
        assert result.item.source_type is KnowledgeSourceType.URL
        assert result.item.source_id == url_source_id(message.user_id, canonical)
        assert result.item.content == canonical

        events = await _extraction_events_for(session_factory, item_id=result.item.id)
        _assert_single_extraction_event(events, item_id=result.item.id)
    finally:
        await _cleanup(session_factory, [message])


async def test_concurrent_url_creation_creates_one_item(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    user = TelegramUserCreate(telegram_user_id=_unique_telegram_id(), first_name="Alice")
    chat_id = _unique_telegram_id()
    first_message = await _save_message(
        session_factory,
        text="HTTPS://Example.COM:443/a#frag",
        user=user,
        telegram_chat_id=chat_id,
    )
    second_message = await _save_message(
        session_factory,
        text="https://example.com/a",
        user=user,
        telegram_chat_id=chat_id,
    )
    barrier = asyncio.Barrier(2)

    async def raced_create(
        self: KnowledgeItemRepository,
        **kwargs: Any,
    ) -> KnowledgeItem | None:
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return await original_create(self, **kwargs)

    original_create = KnowledgeItemRepository.create_if_absent
    monkeypatch.setattr(KnowledgeItemRepository, "create_if_absent", raced_create)

    async def _call(message_id: uuid.UUID) -> KnowledgeItemCreationResult:
        async with session_factory() as session:
            return await KnowledgeItemService(session).create_from_saved_message(message_id)

    try:
        first, second = await asyncio.gather(
            _call(first_message.id),
            _call(second_message.id),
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

        items = await _items_for_user(session_factory, user_id=first_message.user_id)
        assert len(items) == 1
        assert items[0].id == first.item.id
        assert items[0].source_type is KnowledgeSourceType.URL

        events = await _extraction_events_for(session_factory, item_id=first.item.id)
        _assert_single_extraction_event(events, item_id=first.item.id)
    finally:
        await _cleanup(session_factory, [first_message, second_message])
