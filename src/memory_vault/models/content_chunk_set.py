import uuid
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Uuid

from memory_vault.models.base import Base, TimestampMixin


class ContentChunkSet(TimestampMixin, Base):
    __tablename__ = "content_chunk_sets"

    __table_args__ = (
        UniqueConstraint(
            "content_extraction_id",
            "config_hash",
            name="uq_content_chunk_sets_extraction_config",
        ),
        CheckConstraint(
            "strategy_version >= 1",
            name="strategy_version_positive",
        ),
        CheckConstraint(
            "tokenizer_version >= 1",
            name="tokenizer_version_positive",
        ),
        CheckConstraint(
            "target_tokens > 0",
            name="target_tokens_positive",
        ),
        CheckConstraint(
            "max_tokens >= target_tokens",
            name="max_tokens_at_least_target",
        ),
        CheckConstraint(
            "overlap_tokens >= 0 AND overlap_tokens < target_tokens",
            name="overlap_tokens_bounds",
        ),
        CheckConstraint(
            "strategy_name <> ''",
            name="strategy_name_non_empty",
        ),
        CheckConstraint(
            "tokenizer_name <> ''",
            name="tokenizer_name_non_empty",
        ),
        CheckConstraint(
            "config_hash ~ '^[0-9a-f]{64}$'",
            name="config_hash_valid",
        ),
        CheckConstraint(
            "source_content_hash ~ '^[0-9a-f]{64}$'",
            name="source_content_hash_valid",
        ),
        CheckConstraint(
            "chunk_count >= 1",
            name="chunk_count_positive",
        ),
        CheckConstraint(
            "total_tokens >= 0",
            name="total_tokens_non_negative",
        ),
        CheckConstraint(
            "jsonb_typeof(source_metadata) = 'object'",
            name="source_metadata_object",
        ),
        Index(
            "ix_content_chunk_sets_knowledge_item_id",
            "knowledge_item_id",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        nullable=False,
    )

    content_extraction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("content_extractions.id", ondelete="CASCADE"),
        nullable=False,
    )

    knowledge_item_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("knowledge_items.id", ondelete="CASCADE"),
        nullable=False,
    )

    strategy_name: Mapped[str] = mapped_column(String(64), nullable=False)
    strategy_version: Mapped[int] = mapped_column(Integer, nullable=False)
    tokenizer_name: Mapped[str] = mapped_column(String(64), nullable=False)
    tokenizer_version: Mapped[int] = mapped_column(Integer, nullable=False)
    target_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    max_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    overlap_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    source_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source_title: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
