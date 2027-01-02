import uuid

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Uuid

from memory_vault.models.base import Base, TimestampMixin


class ChunkEmbedding(TimestampMixin, Base):
    __tablename__ = "chunk_embeddings"

    __table_args__ = (
        UniqueConstraint(
            "embedding_set_id",
            "chunk_id",
            name="uq_chunk_embeddings_set_chunk",
        ),
        CheckConstraint(
            "dimensions > 0",
            name="dimensions_positive",
        ),
        CheckConstraint(
            "vector_dims(embedding) = dimensions",
            name="embedding_dimensions_match",
        ),
        CheckConstraint(
            "chunk_content_hash ~ '^[0-9a-f]{64}$'",
            name="chunk_content_hash_valid",
        ),
        Index(
            "ix_chunk_embeddings_chunk_id",
            "chunk_id",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        nullable=False,
    )

    embedding_set_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("chunk_embedding_sets.id", ondelete="CASCADE"),
        nullable=False,
    )

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("content_chunks.id", ondelete="CASCADE"),
        nullable=False,
    )

    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(VECTOR(), nullable=False)
    chunk_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
