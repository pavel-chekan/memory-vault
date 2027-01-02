import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Uuid

from memory_vault.models.base import Base, TimestampMixin


class ChunkEmbeddingSet(TimestampMixin, Base):
    __tablename__ = "chunk_embedding_sets"

    __table_args__ = (
        UniqueConstraint(
            "chunk_set_id",
            "spec_hash",
            name="uq_chunk_embedding_sets_chunk_set_spec",
        ),
        CheckConstraint(
            "provider <> ''",
            name="provider_non_empty",
        ),
        CheckConstraint(
            "model <> ''",
            name="model_non_empty",
        ),
        CheckConstraint(
            "dimensions > 0",
            name="dimensions_positive",
        ),
        CheckConstraint(
            "spec_hash ~ '^[0-9a-f]{64}$'",
            name="spec_hash_valid",
        ),
        Index(
            "ix_chunk_embedding_sets_spec_completed",
            "spec_hash",
            postgresql_where=text("completed_at IS NOT NULL"),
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

    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    spec_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
