import uuid
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Uuid

from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models.base import Base, TimestampMixin


class ContentExtraction(TimestampMixin, Base):
    __tablename__ = "content_extractions"

    __table_args__ = (
        CheckConstraint(
            "(extractor_type IS NULL) = (extractor_version IS NULL)",
            name="extractor_pair_consistency",
        ),
        CheckConstraint(
            "extractor_version >= 1",
            name="extractor_version_positive",
        ),
        CheckConstraint(
            "status NOT IN ('SUCCESS', 'EMPTY') "
            "OR (extractor_type IS NOT NULL AND extractor_version IS NOT NULL)",
            name="terminal_has_extractor",
        ),
        CheckConstraint(
            "status <> 'SUCCESS' OR ("
            "content IS NOT NULL AND content_hash IS NOT NULL "
            "AND error_code IS NULL AND error_message IS NULL "
            "AND empty_reason IS NULL)",
            name="success_consistency",
        ),
        CheckConstraint(
            "status <> 'EMPTY' OR ("
            "content IS NULL AND content_hash IS NULL "
            "AND empty_reason IS NOT NULL "
            "AND error_code IS NULL AND error_message IS NULL)",
            name="empty_consistency",
        ),
        CheckConstraint(
            "status <> 'FAILED' OR ("
            "content IS NULL AND content_hash IS NULL "
            "AND error_code IS NOT NULL AND empty_reason IS NULL)",
            name="failed_consistency",
        ),
        Index(
            "ix_content_extractions_knowledge_item_id",
            "knowledge_item_id",
        ),
        Index(
            "uq_content_extractions_item_type_version_terminal",
            "knowledge_item_id",
            "extractor_type",
            "extractor_version",
            unique=True,
            postgresql_where=text("status IN ('SUCCESS', 'EMPTY')"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        nullable=False,
    )

    knowledge_item_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("knowledge_items.id", ondelete="CASCADE"),
        nullable=False,
    )

    extractor_type: Mapped[ExtractorType | None] = mapped_column(
        Enum(
            ExtractorType,
            name="content_extraction_extractor_type",
            native_enum=False,
            create_constraint=True,
            length=16,
            values_callable=lambda enum: [member.value for member in enum],
        ),
        nullable=True,
    )

    extractor_version: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    status: Mapped[ExtractionStatus] = mapped_column(
        Enum(
            ExtractionStatus,
            name="content_extraction_status",
            native_enum=False,
            create_constraint=True,
            length=16,
            values_callable=lambda enum: [member.value for member in enum],
        ),
        nullable=False,
    )

    title: Mapped[str | None] = mapped_column(Text, nullable=True)

    content: Mapped[str | None] = mapped_column(Text, nullable=True)

    content_hash: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    extraction_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    error_code: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    empty_reason: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )
