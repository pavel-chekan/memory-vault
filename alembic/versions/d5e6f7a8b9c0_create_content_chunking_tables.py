"""create content chunking tables

Revision ID: d5e6f7a8b9c0
Revises: c4d5e6f7a8b9
Create Date: 2027-01-01 00:00:00.000000

Adds the additive content-chunking persistence layer. Chunk sets and chunks
never mutate ``knowledge_items`` or ``content_extractions``; rebuilds create
new sets keyed by config hash.

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "d5e6f7a8b9c0"
down_revision: str | Sequence[str] | None = "c4d5e6f7a8b9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "content_chunk_sets",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("content_extraction_id", sa.Uuid(), nullable=False),
        sa.Column("knowledge_item_id", sa.Uuid(), nullable=False),
        sa.Column("strategy_name", sa.String(length=64), nullable=False),
        sa.Column("strategy_version", sa.Integer(), nullable=False),
        sa.Column("tokenizer_name", sa.String(length=64), nullable=False),
        sa.Column("tokenizer_version", sa.Integer(), nullable=False),
        sa.Column("target_tokens", sa.Integer(), nullable=False),
        sa.Column("max_tokens", sa.Integer(), nullable=False),
        sa.Column("overlap_tokens", sa.Integer(), nullable=False),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("total_tokens", sa.Integer(), nullable=False),
        sa.Column("source_content_hash", sa.String(length=64), nullable=False),
        sa.Column("source_title", sa.Text(), nullable=True),
        sa.Column(
            "source_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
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
            "strategy_version >= 1",
            name=op.f("ck_content_chunk_sets_strategy_version_positive"),
        ),
        sa.CheckConstraint(
            "tokenizer_version >= 1",
            name=op.f("ck_content_chunk_sets_tokenizer_version_positive"),
        ),
        sa.CheckConstraint(
            "target_tokens > 0",
            name=op.f("ck_content_chunk_sets_target_tokens_positive"),
        ),
        sa.CheckConstraint(
            "max_tokens >= target_tokens",
            name=op.f("ck_content_chunk_sets_max_tokens_at_least_target"),
        ),
        sa.CheckConstraint(
            "overlap_tokens >= 0 AND overlap_tokens < target_tokens",
            name=op.f("ck_content_chunk_sets_overlap_tokens_bounds"),
        ),
        sa.CheckConstraint(
            "strategy_name <> ''",
            name=op.f("ck_content_chunk_sets_strategy_name_non_empty"),
        ),
        sa.CheckConstraint(
            "tokenizer_name <> ''",
            name=op.f("ck_content_chunk_sets_tokenizer_name_non_empty"),
        ),
        sa.CheckConstraint(
            "config_hash ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_content_chunk_sets_config_hash_valid"),
        ),
        sa.CheckConstraint(
            "source_content_hash ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_content_chunk_sets_source_content_hash_valid"),
        ),
        sa.CheckConstraint(
            "chunk_count >= 1",
            name=op.f("ck_content_chunk_sets_chunk_count_positive"),
        ),
        sa.CheckConstraint(
            "total_tokens >= 0",
            name=op.f("ck_content_chunk_sets_total_tokens_non_negative"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(source_metadata) = 'object'",
            name=op.f("ck_content_chunk_sets_source_metadata_object"),
        ),
        sa.ForeignKeyConstraint(
            ["content_extraction_id"],
            ["content_extractions.id"],
            name=op.f(
                "fk_content_chunk_sets_content_extraction_id_content_extractions"
            ),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_item_id"],
            ["knowledge_items.id"],
            name=op.f("fk_content_chunk_sets_knowledge_item_id_knowledge_items"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_content_chunk_sets")),
        sa.UniqueConstraint(
            "content_extraction_id",
            "config_hash",
            name=op.f("uq_content_chunk_sets_extraction_config"),
        ),
    )
    op.create_index(
        "ix_content_chunk_sets_knowledge_item_id",
        "content_chunk_sets",
        ["knowledge_item_id"],
        unique=False,
    )
    op.create_table(
        "content_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("chunk_set_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.Column("page_start", sa.Integer(), nullable=True),
        sa.Column("page_end", sa.Integer(), nullable=True),
        sa.Column(
            "heading_path",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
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
            "chunk_index >= 0",
            name=op.f("ck_content_chunks_chunk_index_non_negative"),
        ),
        sa.CheckConstraint(
            "char_length(content) > 0",
            name=op.f("ck_content_chunks_content_non_empty"),
        ),
        sa.CheckConstraint(
            "char_length(content) = end_char - start_char",
            name=op.f("ck_content_chunks_content_length_matches_span"),
        ),
        sa.CheckConstraint(
            "start_char >= 0",
            name=op.f("ck_content_chunks_start_char_non_negative"),
        ),
        sa.CheckConstraint(
            "end_char > start_char",
            name=op.f("ck_content_chunks_end_char_positive_span"),
        ),
        sa.CheckConstraint(
            "token_count >= 0",
            name=op.f("ck_content_chunks_token_count_non_negative"),
        ),
        sa.CheckConstraint(
            "content_hash ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_content_chunks_content_hash_valid"),
        ),
        sa.CheckConstraint(
            "(page_start IS NULL) = (page_end IS NULL)",
            name=op.f("ck_content_chunks_page_pair_consistency"),
        ),
        sa.CheckConstraint(
            "page_start IS NULL OR page_start >= 1",
            name=op.f("ck_content_chunks_page_start_positive"),
        ),
        sa.CheckConstraint(
            "page_end IS NULL OR page_end >= page_start",
            name=op.f("ck_content_chunks_page_end_ordering"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(heading_path) = 'array'",
            name=op.f("ck_content_chunks_heading_path_array"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(metadata) = 'object'",
            name=op.f("ck_content_chunks_metadata_object"),
        ),
        sa.ForeignKeyConstraint(
            ["chunk_set_id"],
            ["content_chunk_sets.id"],
            name=op.f("fk_content_chunks_chunk_set_id_content_chunk_sets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_content_chunks")),
        sa.UniqueConstraint(
            "chunk_set_id",
            "chunk_index",
            name=op.f("uq_content_chunks_set_index"),
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("content_chunks")
    op.drop_index(
        "ix_content_chunk_sets_knowledge_item_id",
        table_name="content_chunk_sets",
    )
    op.drop_table("content_chunk_sets")
