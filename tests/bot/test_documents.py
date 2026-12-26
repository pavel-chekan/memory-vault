import logging
from datetime import UTC, datetime

import pytest
from aiogram.enums import ChatType
from aiogram.types import Chat, Document, Message, Update, User
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memory_vault.bot.handlers.documents import handle_document
from memory_vault.models.outbox_event import OutboxEvent
from memory_vault.models.source_file import SourceFile, SourceFileStatus
from memory_vault.schemas.source_files import TelegramDocumentCreate
from memory_vault.services.source_files import (
    SOURCE_FILE_RECEIVED_EVENT_TYPE,
    SourceFileService,
)

SessionFactory = async_sessionmaker[AsyncSession]

MESSAGE_DATE = datetime(2026, 12, 19, 10, 0, tzinfo=UTC)


def _message(
    *,
    update_id: int = 992001,
    chat_id: int = 2701,
    message_id: int = 72,
    user_id: int = 8801,
    file_id: str = "telegram-file-id",
    file_unique_id: str = "unique-file-id",
    file_name: str | None = "Report.pdf",
    mime_type: str | None = "application/pdf",
    file_size: int | None = 4096,
    has_sender: bool = True,
) -> tuple[Message, Update]:
    sender = User(
        id=user_id,
        is_bot=False,
        first_name="Alice",
        username="alice",
        language_code="en",
    )
    document = Document(
        file_id=file_id,
        file_unique_id=file_unique_id,
        file_name=file_name,
        mime_type=mime_type,
        file_size=file_size,
    )
    message = Message(
        message_id=message_id,
        date=MESSAGE_DATE,
        chat=Chat(id=chat_id, type=ChatType.PRIVATE),
        from_user=sender if has_sender else None,
        document=document,
    )

    return message, Update(update_id=update_id, message=message)


async def test_handler_maps_document_to_service_dto(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[TelegramDocumentCreate] = []

    async def fake_register(
        self: SourceFileService,
        data: TelegramDocumentCreate,
    ) -> None:
        captured.append(data)

    monkeypatch.setattr(SourceFileService, "register_incoming_document", fake_register)
    message, update = _message()

    await handle_document(
        message=message,
        event_update=update,
        session_factory=session_factory,
    )

    assert len(captured) == 1
    data = captured[0]
    assert data.telegram_update_id == 992001
    assert data.telegram_chat_id == 2701
    assert data.telegram_message_id == 72
    assert data.file_id == "telegram-file-id"
    assert data.file_unique_id == "unique-file-id"
    assert data.original_filename == "Report.pdf"
    assert data.declared_mime_type == "application/pdf"
    assert data.declared_size_bytes == 4096
    assert data.user.telegram_user_id == 8801
    assert data.user.username == "alice"
    assert data.user.first_name == "Alice"
    assert data.user.last_name is None
    assert data.user.language_code == "en"


async def test_handler_accepts_pdf_mime_case_insensitively(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[TelegramDocumentCreate] = []

    async def fake_register(
        self: SourceFileService,
        data: TelegramDocumentCreate,
    ) -> None:
        captured.append(data)

    monkeypatch.setattr(SourceFileService, "register_incoming_document", fake_register)
    message, update = _message(
        mime_type="APPLICATION/PDF",
        file_name="report.bin",
    )

    await handle_document(
        message=message,
        event_update=update,
        session_factory=session_factory,
    )

    assert len(captured) == 1


async def test_handler_accepts_pdf_suffix_when_mime_absent(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[TelegramDocumentCreate] = []

    async def fake_register(
        self: SourceFileService,
        data: TelegramDocumentCreate,
    ) -> None:
        captured.append(data)

    monkeypatch.setattr(SourceFileService, "register_incoming_document", fake_register)
    message, update = _message(mime_type=None, file_name="REPORT.PDF")

    await handle_document(
        message=message,
        event_update=update,
        session_factory=session_factory,
    )

    assert len(captured) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"has_sender": False},
        {"mime_type": "application/octet-stream", "file_name": "report.pdf"},
        {"mime_type": None, "file_name": "report.txt"},
        {"mime_type": None, "file_name": None},
        {"file_id": ""},
        {"file_unique_id": ""},
    ],
)
async def test_handler_ignores_unusable_or_non_pdf_documents(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kwargs: dict[str, object],
) -> None:
    called = False

    async def fake_register(
        self: SourceFileService,
        data: TelegramDocumentCreate,
    ) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(SourceFileService, "register_incoming_document", fake_register)
    message, update = _message(**kwargs)  # type: ignore[arg-type]

    with caplog.at_level(logging.DEBUG, logger="memory_vault.bot.handlers.documents"):
        await handle_document(
            message=message,
            event_update=update,
            session_factory=session_factory,
        )

    assert called is False
    assert caplog.records


async def test_handler_persists_source_file_and_event(
    session_factory: SessionFactory,
) -> None:
    message, update = _message(
        update_id=992101,
        chat_id=2711,
        message_id=82,
        user_id=8811,
    )

    await handle_document(
        message=message,
        event_update=update,
        session_factory=session_factory,
    )

    async with session_factory() as session:
        stored = await session.scalar(
            select(SourceFile).where(SourceFile.telegram_update_id == 992101)
        )
        assert stored is not None
        event = await session.scalar(
            select(OutboxEvent).where(OutboxEvent.aggregate_id == stored.id)
        )

    assert stored.status is SourceFileStatus.PENDING
    assert stored.telegram_chat_id == 2711
    assert stored.telegram_message_id == 82
    assert stored.original_filename == "Report.pdf"
    assert event is not None
    assert event.event_type == SOURCE_FILE_RECEIVED_EVENT_TYPE
    assert event.payload == {"source_file_id": str(stored.id)}


async def test_handler_duplicate_update_is_noop(
    session_factory: SessionFactory,
) -> None:
    message, update = _message(update_id=992201, chat_id=2721, message_id=92, user_id=8821)

    await handle_document(message=message, event_update=update, session_factory=session_factory)
    await handle_document(message=message, event_update=update, session_factory=session_factory)

    async with session_factory() as session:
        files = await session.scalar(
            select(func.count())
            .select_from(SourceFile)
            .where(SourceFile.telegram_update_id == 992201)
        )
        stored = await session.scalar(
            select(SourceFile).where(SourceFile.telegram_update_id == 992201)
        )
        assert stored is not None
        events = await session.scalar(
            select(func.count())
            .select_from(OutboxEvent)
            .where(
                OutboxEvent.event_type == SOURCE_FILE_RECEIVED_EVENT_TYPE,
                OutboxEvent.aggregate_id == stored.id,
            )
        )

    assert files == 1
    assert events == 1


async def test_handler_handles_unicode_and_empty_filenames(
    session_factory: SessionFactory,
) -> None:
    unicode_message, unicode_update = _message(
        update_id=992301,
        chat_id=2731,
        message_id=102,
        user_id=8831,
        file_name="отчёт.pdf",
    )
    empty_message, empty_update = _message(
        update_id=992302,
        chat_id=2732,
        message_id=103,
        user_id=8832,
        file_name="",
        mime_type="application/pdf",
    )

    await handle_document(
        message=unicode_message,
        event_update=unicode_update,
        session_factory=session_factory,
    )
    await handle_document(
        message=empty_message,
        event_update=empty_update,
        session_factory=session_factory,
    )

    async with session_factory() as session:
        unicode_row = await session.scalar(
            select(SourceFile).where(SourceFile.telegram_update_id == 992301)
        )
        empty_row = await session.scalar(
            select(SourceFile).where(SourceFile.telegram_update_id == 992302)
        )

    assert unicode_row is not None
    assert unicode_row.original_filename == "отчёт.pdf"
    assert empty_row is not None
    assert empty_row.original_filename == ""


@pytest.mark.parametrize(
    "file_size",
    [0, -1, 2 * 1024 * 1024 * 1024 + 1],
)
async def test_handler_catches_invalid_document_metadata(
    session_factory: SessionFactory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    file_size: int,
) -> None:
    called = False

    async def fake_register(
        self: SourceFileService,
        data: TelegramDocumentCreate,
    ) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(SourceFileService, "register_incoming_document", fake_register)
    message, update = _message(
        update_id=992501,
        file_name="secret-filename.pdf",
        file_size=file_size,
    )

    with caplog.at_level(logging.WARNING, logger="memory_vault.bot.handlers.documents"):
        await handle_document(
            message=message,
            event_update=update,
            session_factory=session_factory,
        )

    assert called is False
    warnings = [
        record.getMessage() for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert warnings
    assert any("declared_size_bytes" in warning for warning in warnings)
    assert any(str(message.message_id) in warning for warning in warnings)
    for warning in warnings:
        assert str(file_size) not in warning
        assert "secret-filename.pdf" not in warning
