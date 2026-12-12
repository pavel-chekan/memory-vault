import uuid
from datetime import UTC, datetime
from hashlib import sha256

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.models.knowledge_item import (
    KnowledgeItem,
    KnowledgeItemStatus,
    KnowledgeSourceType,
)
from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.models.saved_message import SavedMessage
from memory_vault.models.user import User
from memory_vault.repositories.knowledge_items import KnowledgeItemRepository
from memory_vault.schemas.messages import TelegramMessageCreate
from memory_vault.schemas.users import TelegramUserCreate
from memory_vault.services.saved_messages import SavedMessageService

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


async def _cleanup(session_factory: SessionFactory, message: SavedMessage) -> None:
    async with session_factory() as session:
        await session.execute(delete(OutboxEvent).where(OutboxEvent.aggregate_id == message.id))
        await session.execute(delete(KnowledgeItem).where(KnowledgeItem.source_id == message.id))
        await session.execute(delete(SavedMessage).where(SavedMessage.id == message.id))
        await session.execute(delete(User).where(User.id == message.user_id))
        await session.commit()


async def test_create_if_absent_inserts_once(
    session_factory: SessionFactory,
) -> None:
    message = await _save_message(session_factory, text="remember this")

    try:
        async with session_factory() as session:
            repo = KnowledgeItemRepository(session)
            item = await repo.create_if_absent(
                user_id=message.user_id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
                content="remember the milk",
                content_hash=sha256(b"remember the milk").hexdigest(),
            )
            await session.commit()

        assert item is not None
        assert item.content == "remember the milk"
        assert item.content_hash == sha256(b"remember the milk").hexdigest()
        assert item.user_id == message.user_id
        assert item.source_type == KnowledgeSourceType.TELEGRAM_MESSAGE
        assert item.source_id == message.id
        assert item.status == KnowledgeItemStatus.PENDING
        assert item.title is None

        assert await _count_knowledge_items(session_factory, source_id=message.id) == 1
    finally:
        await _cleanup(session_factory, message)


async def test_create_if_absent_returns_none_on_conflict(
    session_factory: SessionFactory,
) -> None:
    message = await _save_message(session_factory, text="remember this")

    try:
        async with session_factory() as session:
            repo = KnowledgeItemRepository(session)
            first = await repo.create_if_absent(
                user_id=message.user_id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
                content="first content",
                content_hash=sha256(b"first content").hexdigest(),
            )
            second = await repo.create_if_absent(
                user_id=message.user_id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
                content="second content",
                content_hash=sha256(b"second content").hexdigest(),
            )
            await session.commit()

        assert first is not None
        assert second is None

        async with session_factory() as session:
            stored = await session.scalar(
                select(KnowledgeItem).where(KnowledgeItem.source_id == message.id)
            )

        assert stored is not None
        assert stored.content == "first content"
        assert stored.content_hash == sha256(b"first content").hexdigest()
        assert await _count_knowledge_items(session_factory, source_id=message.id) == 1
    finally:
        await _cleanup(session_factory, message)


async def test_get_by_source_returns_item_and_none(
    session_factory: SessionFactory,
) -> None:
    message = await _save_message(session_factory, text="remember this")

    try:
        async with session_factory() as session:
            repo = KnowledgeItemRepository(session)
            item = await repo.create_if_absent(
                user_id=message.user_id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
                content="some content",
                content_hash=sha256(b"some content").hexdigest(),
            )
            await session.commit()

        assert item is not None

        async with session_factory() as session:
            repo = KnowledgeItemRepository(session)
            found = await repo.get_by_source(
                user_id=message.user_id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
            )
            missing = await repo.get_by_source(
                user_id=message.user_id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=uuid.uuid4(),
            )

        assert found is not None
        assert found.id == item.id
        assert found.content == "some content"
        assert missing is None
    finally:
        await _cleanup(session_factory, message)


async def test_get_by_id_returns_item_and_none(
    session_factory: SessionFactory,
) -> None:
    message = await _save_message(session_factory, text="remember this")

    try:
        async with session_factory() as session:
            repo = KnowledgeItemRepository(session)
            item = await repo.create_if_absent(
                user_id=message.user_id,
                source_type=KnowledgeSourceType.TELEGRAM_MESSAGE,
                source_id=message.id,
                content="some content",
                content_hash=sha256(b"some content").hexdigest(),
            )
            await session.commit()

        assert item is not None

        async with session_factory() as session:
            repo = KnowledgeItemRepository(session)
            found = await repo.get_by_id(item.id)
            missing = await repo.get_by_id(uuid.uuid4())

        assert found is not None
        assert found.id == item.id
        assert found.content == "some content"
        assert missing is None
    finally:
        await _cleanup(session_factory, message)


async def test_create_if_absent_cross_tenant_same_source_allowed(
    session_factory: SessionFactory,
) -> None:
    message_a = await _save_message(session_factory, text="tenant a")
    message_b = await _save_message(session_factory, text="tenant b")

    source_id = uuid.uuid4()

    try:
        async with session_factory() as session:
            repo = KnowledgeItemRepository(session)
            item_a = await repo.create_if_absent(
                user_id=message_a.user_id,
                source_type=KnowledgeSourceType.URL,
                source_id=source_id,
                content="tenant a content",
                content_hash=sha256(b"tenant a content").hexdigest(),
            )
            item_b = await repo.create_if_absent(
                user_id=message_b.user_id,
                source_type=KnowledgeSourceType.URL,
                source_id=source_id,
                content="tenant b content",
                content_hash=sha256(b"tenant b content").hexdigest(),
            )
            await session.commit()

        assert item_a is not None
        assert item_b is not None
        assert item_a.id != item_b.id

        async with session_factory() as session:
            repo = KnowledgeItemRepository(session)
            found_a = await repo.get_by_source(
                user_id=message_a.user_id,
                source_type=KnowledgeSourceType.URL,
                source_id=source_id,
            )
            found_b = await repo.get_by_source(
                user_id=message_b.user_id,
                source_type=KnowledgeSourceType.URL,
                source_id=source_id,
            )
            cross_a = await repo.get_by_source(
                user_id=message_a.user_id,
                source_type=KnowledgeSourceType.URL,
                source_id=message_b.id,
            )

        assert found_a is not None
        assert found_b is not None
        assert cross_a is None
    finally:
        async with session_factory() as session:
            await session.execute(delete(KnowledgeItem).where(KnowledgeItem.source_id == source_id))
            await session.execute(
                delete(OutboxEvent).where(
                    OutboxEvent.aggregate_id.in_([message_a.id, message_b.id])
                )
            )
            await session.execute(
                delete(SavedMessage).where(SavedMessage.id.in_([message_a.id, message_b.id]))
            )
            await session.execute(
                delete(User).where(User.id.in_([message_a.user_id, message_b.user_id]))
            )
            await session.commit()
