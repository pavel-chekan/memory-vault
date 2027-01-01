import uuid
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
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


class ContentChunk(TimestampMixin, Base):
    __tablename__ = "content_chunks"

    __table_args__ = (
        UniqueConstraint(
            "chunk_set_id",
            "chunk_index",
            name="uq_content_chunks_set_index",
        ),
        CheckConstraint(
            "chunk_index >= 0",
            name="chunk_index_non_negative",
        ),
        CheckConstraint(
            "char_length(content) > 0",
            name="content_non_empty",
        ),
        CheckConstraint(
            "char_length(content) = end_char - start_char",
            name="content_length_matches_span",
        ),
        CheckConstraint(
            "start_char >= 0",
            name="start_char_non_negative",
        ),
        CheckConstraint(
            "end_char > start_char",
            name="end_char_positive_span",
        ),
        CheckConstraint(
            "token_count >= 0",
            name="token_count_non_negative",
        ),
        CheckConstraint(
            "content_hash ~ '^[0-9a-f]{64}$'",
            name="content_hash_valid",
        ),
        CheckConstraint(
            "(page_start IS NULL) = (page_end IS NULL)",
            name="page_pair_consistency",
        ),
        CheckConstraint(
            "page_start IS NULL OR page_start >= 1",
            name="page_start_positive",
        ),
        CheckConstraint(
            "page_end IS NULL OR page_end >= page_start",
            name="page_end_ordering",
        ),
        CheckConstraint(
            "jsonb_typeof(heading_path) = 'array'",
            name="heading_path_array",
        ),
        CheckConstraint(
            "jsonb_typeof(metadata) = 'object'",
            name="metadata_object",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        nullable=False,
    )

    chunk_set_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("content_chunk_sets.id", ondelete="CASCADE"),
        nullable=False,
    )

    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)

    heading_path: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )

    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )
