import uuid
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Enum,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Uuid

from memory_vault.models.base import Base, TimestampMixin

# Declared sizes can exceed what the bot may download (Telegram reports sizes
# for files bots cannot fetch); the row is recorded and the worker rejects it
# terminally, so a FAILED record exists. 2 GiB is Telegram's hard upper bound.
MAX_DECLARED_SOURCE_FILE_BYTES = 2 * 1024 * 1024 * 1024
MAX_STORED_SOURCE_FILE_BYTES = 20 * 1024 * 1024


class SourceFileStatus(StrEnum):
    PENDING = "PENDING"
    STORED = "STORED"
    FAILED = "FAILED"


class SourceFile(TimestampMixin, Base):
    __tablename__ = "source_files"

    __table_args__ = (
        UniqueConstraint(
            "telegram_update_id",
            name="uq_source_files_telegram_update_id",
        ),
        UniqueConstraint(
            "telegram_chat_id",
            "telegram_message_id",
            name="uq_source_files_chat_message",
        ),
        UniqueConstraint(
            "storage_key",
            name="uq_source_files_storage_key",
        ),
        CheckConstraint(
            f"declared_size_bytes IS NULL OR ("
            f"declared_size_bytes > 0 AND "
            f"declared_size_bytes <= {MAX_DECLARED_SOURCE_FILE_BYTES})",
            name="declared_size_valid",
        ),
        CheckConstraint(
            f"actual_size_bytes IS NULL OR ("
            f"actual_size_bytes > 0 AND "
            f"actual_size_bytes <= {MAX_STORED_SOURCE_FILE_BYTES})",
            name="actual_size_valid",
        ),
        CheckConstraint(
            "sha256 IS NULL OR sha256 ~ '^[0-9a-f]{64}$'",
            name="sha256_valid",
        ),
        CheckConstraint(
            "status <> 'STORED' OR ("
            "sha256 IS NOT NULL AND actual_size_bytes IS NOT NULL "
            "AND detected_mime_type IS NOT NULL "
            "AND error_code IS NULL AND error_message IS NULL)",
            name="stored_consistency",
        ),
        CheckConstraint(
            "status <> 'FAILED' OR error_code IS NOT NULL",
            name="failed_has_error_code",
        ),
        CheckConstraint(
            "status = 'FAILED' OR (error_code IS NULL AND error_message IS NULL)",
            name="errors_only_when_failed",
        ),
        CheckConstraint(
            "status <> 'FAILED' OR ("
            "sha256 IS NULL AND actual_size_bytes IS NULL "
            "AND detected_mime_type IS NULL)",
            name="failed_is_empty",
        ),
        CheckConstraint(
            "status <> 'PENDING' OR ("
            "sha256 IS NULL AND actual_size_bytes IS NULL "
            "AND detected_mime_type IS NULL "
            "AND error_code IS NULL AND error_message IS NULL)",
            name="pending_is_empty",
        ),
        CheckConstraint(
            "storage_key <> ''",
            name="storage_key_non_empty",
        ),
        Index(
            "ix_source_files_user_id_created_at",
            "user_id",
            "created_at",
        ),
        Index(
            "ix_source_files_user_id_telegram_file_unique_id",
            "user_id",
            "telegram_file_unique_id",
        ),
        Index(
            "ix_source_files_pending_updated_at",
            "updated_at",
            postgresql_where=text("status = 'PENDING'"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        nullable=False,
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )

    telegram_update_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    telegram_chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    telegram_message_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    telegram_file_id: Mapped[str] = mapped_column(String(256), nullable=False)
    telegram_file_unique_id: Mapped[str] = mapped_column(String(64), nullable=False)

    original_filename: Mapped[str | None] = mapped_column(Text, nullable=True)
    declared_mime_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    declared_size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    detected_mime_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    actual_size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    storage_key: Mapped[str] = mapped_column(String(512), nullable=False)

    status: Mapped[SourceFileStatus] = mapped_column(
        Enum(
            SourceFileStatus,
            name="source_file_status",
            native_enum=False,
            create_constraint=True,
            length=16,
            values_callable=lambda enum: [member.value for member in enum],
        ),
        nullable=False,
        default=SourceFileStatus.PENDING,
        server_default=SourceFileStatus.PENDING.value,
    )

    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
