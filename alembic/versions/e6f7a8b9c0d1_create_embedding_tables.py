"""create embedding tables

Revision ID: e6f7a8b9c0d1
Revises: d5e6f7a8b9c0
Create Date: 2027-01-02 00:00:00.000000

Adds the additive embedding persistence layer: ``chunk_embedding_sets`` (one
row per chunk set and embedding spec) and ``chunk_embeddings`` (one vector per
chunk and embedding set). The pgvector ``vector`` extension is created on
upgrade and deliberately **not** dropped on downgrade because other schemas
may rely on it and DROP EXTENSION would fail or cascade unexpectedly.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR

# revision identifiers, used by Alembic.
revision: str = "e6f7a8b9c0d1"
down_revision: str | Sequence[str] | None = "d5e6f7a8b9c0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "chunk_embedding_sets",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("chunk_set_id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("spec_hash", sa.String(length=64), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "provider <> ''",
            name=op.f("ck_chunk_embedding_sets_provider_non_empty"),
        ),
        sa.CheckConstraint(
            "model <> ''",
            name=op.f("ck_chunk_embedding_sets_model_non_empty"),
        ),
        sa.CheckConstraint(
            "dimensions > 0",
            name=op.f("ck_chunk_embedding_sets_dimensions_positive"),
        ),
        sa.CheckConstraint(
            "spec_hash ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_chunk_embedding_sets_spec_hash_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["chunk_set_id"],
            ["content_chunk_sets.id"],
            name=op.f("fk_chunk_embedding_sets_chunk_set_id_content_chunk_sets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunk_embedding_sets")),
        sa.UniqueConstraint(
            "chunk_set_id",
            "spec_hash",
            name=op.f("uq_chunk_embedding_sets_chunk_set_spec"),
        ),
    )
    op.create_index(
        "ix_chunk_embedding_sets_spec_completed",
        "chunk_embedding_sets",
        ["spec_hash"],
        unique=False,
        postgresql_where=sa.text("completed_at IS NOT NULL"),
    )
    op.create_table(
        "chunk_embeddings",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("embedding_set_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("embedding", VECTOR(), nullable=False),
        sa.Column("chunk_content_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "dimensions > 0",
            name=op.f("ck_chunk_embeddings_dimensions_positive"),
        ),
        sa.CheckConstraint(
            "vector_dims(embedding) = dimensions",
            name=op.f("ck_chunk_embeddings_embedding_dimensions_match"),
        ),
        sa.CheckConstraint(
            "chunk_content_hash ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_chunk_embeddings_chunk_content_hash_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["embedding_set_id"],
            ["chunk_embedding_sets.id"],
            name=op.f("fk_chunk_embeddings_embedding_set_id_chunk_embedding_sets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["content_chunks.id"],
            name=op.f("fk_chunk_embeddings_chunk_id_content_chunks"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunk_embeddings")),
        sa.UniqueConstraint(
            "embedding_set_id",
            "chunk_id",
            name=op.f("uq_chunk_embeddings_set_chunk"),
        ),
    )
    op.create_index(
        "ix_chunk_embeddings_chunk_id",
        "chunk_embeddings",
        ["chunk_id"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema without dropping the shared ``vector`` extension."""
    op.drop_index("ix_chunk_embeddings_chunk_id", table_name="chunk_embeddings")
    op.drop_table("chunk_embeddings")
    op.drop_index(
        "ix_chunk_embedding_sets_spec_completed",
        table_name="chunk_embedding_sets",
    )
    op.drop_table("chunk_embedding_sets")
