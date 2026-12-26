import uuid
from datetime import datetime

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from memory_vault.models.source_file import SourceFile, SourceFileStatus


class SourceFileRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_if_absent(
        self,
        *,
        source_file_id: uuid.UUID,
        user_id: uuid.UUID,
        telegram_update_id: int,
        telegram_chat_id: int,
        telegram_message_id: int,
        telegram_file_id: str,
        telegram_file_unique_id: str,
        original_filename: str | None,
        declared_mime_type: str | None,
        declared_size_bytes: int | None,
        storage_key: str,
    ) -> SourceFile | None:
        """Insert the source file unless a Telegram uniqueness key conflicts.

        ``ON CONFLICT DO NOTHING`` intentionally has no conflict target: it
        covers ``telegram_update_id``, ``(telegram_chat_id,
        telegram_message_id)`` and ``storage_key`` in one atomic statement.
        Returns ``None`` when a conflicting row already existed.
        """
        stmt = (
            insert(SourceFile)
            .values(
                id=source_file_id,
                user_id=user_id,
                telegram_update_id=telegram_update_id,
                telegram_chat_id=telegram_chat_id,
                telegram_message_id=telegram_message_id,
                telegram_file_id=telegram_file_id,
                telegram_file_unique_id=telegram_file_unique_id,
                original_filename=original_filename,
                declared_mime_type=declared_mime_type,
                declared_size_bytes=declared_size_bytes,
                storage_key=storage_key,
                status=SourceFileStatus.PENDING,
            )
            .on_conflict_do_nothing()
            .returning(SourceFile)
        )

        result = await self.session.execute(stmt)

        return result.scalar_one_or_none()

    async def get_by_id(self, source_file_id: uuid.UUID) -> SourceFile | None:
        return await self.session.get(SourceFile, source_file_id)

    async def get_for_update(self, source_file_id: uuid.UUID) -> SourceFile | None:
        stmt = select(SourceFile).where(SourceFile.id == source_file_id).with_for_update()
        return await self.session.scalar(stmt)

    async def get_by_storage_key(self, storage_key: str) -> SourceFile | None:
        stmt = select(SourceFile).where(SourceFile.storage_key == storage_key)
        return await self.session.scalar(stmt)

    async def mark_stored(
        self,
        source_file_id: uuid.UUID,
        *,
        detected_mime_type: str,
        actual_size_bytes: int,
        sha256: str,
    ) -> SourceFile | None:
        stmt = (
            update(SourceFile)
            .where(
                SourceFile.id == source_file_id,
                SourceFile.status == SourceFileStatus.PENDING,
            )
            .values(
                status=SourceFileStatus.STORED,
                detected_mime_type=detected_mime_type,
                actual_size_bytes=actual_size_bytes,
                sha256=sha256,
                error_code=None,
                error_message=None,
                updated_at=func.now(),
            )
            .returning(SourceFile)
            .execution_options(
                synchronize_session=False,
                populate_existing=True,
            )
        )

        result = await self.session.execute(stmt)

        return result.scalar_one_or_none()

    async def mark_failed(
        self,
        source_file_id: uuid.UUID,
        *,
        error_code: str,
        error_message: str | None,
    ) -> SourceFile | None:
        stmt = (
            update(SourceFile)
            .where(
                SourceFile.id == source_file_id,
                SourceFile.status == SourceFileStatus.PENDING,
            )
            .values(
                status=SourceFileStatus.FAILED,
                error_code=error_code,
                error_message=error_message,
                updated_at=func.now(),
            )
            .returning(SourceFile)
            .execution_options(
                synchronize_session=False,
                populate_existing=True,
            )
        )

        result = await self.session.execute(stmt)

        return result.scalar_one_or_none()

    async def list_stale_pending(self, older_than: datetime) -> list[SourceFile]:
        stmt = (
            select(SourceFile)
            .where(
                SourceFile.status == SourceFileStatus.PENDING,
                SourceFile.updated_at < older_than,
            )
            .order_by(SourceFile.updated_at, SourceFile.id)
        )

        result = await self.session.scalars(stmt)

        return list(result.all())
