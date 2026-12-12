"""create content_extractions table

Revision ID: 3f9c2b71d8a4
Revises: 797f2e81e9c5
Create Date: 2026-12-12 00:00:00.000000

Adds the additive content-extraction persistence layer. Extractions are stored
separately from ``knowledge_items`` and never mutate the source item.

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "3f9c2b71d8a4"
down_revision: str | Sequence[str] | None = "797f2e81e9c5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "content_extractions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("knowledge_item_id", sa.Uuid(), nullable=False),
        sa.Column("extractor_type", sa.String(length=16), nullable=True),
        sa.Column("extractor_version", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("content", sa.Text(), nullable=True),
        sa.Column("content_hash", sa.String(length=64), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("empty_reason", sa.String(length=64), nullable=True),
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
            "extractor_type IN ('TEXT', 'WEB_PAGE', 'PDF')",
            name=op.f("ck_content_extractions_content_extraction_extractor_type"),
        ),
        sa.CheckConstraint(
            "status IN ('SUCCESS', 'EMPTY', 'FAILED')",
            name=op.f("ck_content_extractions_content_extraction_status"),
        ),
        sa.CheckConstraint(
            "(extractor_type IS NULL) = (extractor_version IS NULL)",
            name=op.f("ck_content_extractions_extractor_pair_consistency"),
        ),
        sa.CheckConstraint(
            "extractor_version >= 1",
            name=op.f("ck_content_extractions_extractor_version_positive"),
        ),
        sa.CheckConstraint(
            "status NOT IN ('SUCCESS', 'EMPTY') "
            "OR (extractor_type IS NOT NULL AND extractor_version IS NOT NULL)",
            name=op.f("ck_content_extractions_terminal_has_extractor"),
        ),
        sa.CheckConstraint(
            "status <> 'SUCCESS' OR ("
            "content IS NOT NULL AND content_hash IS NOT NULL "
            "AND error_code IS NULL AND error_message IS NULL "
            "AND empty_reason IS NULL)",
            name=op.f("ck_content_extractions_success_consistency"),
        ),
        sa.CheckConstraint(
            "status <> 'EMPTY' OR ("
            "content IS NULL AND content_hash IS NULL "
            "AND empty_reason IS NOT NULL "
            "AND error_code IS NULL AND error_message IS NULL)",
            name=op.f("ck_content_extractions_empty_consistency"),
        ),
        sa.CheckConstraint(
            "status <> 'FAILED' OR ("
            "content IS NULL AND content_hash IS NULL "
            "AND error_code IS NOT NULL AND empty_reason IS NULL)",
            name=op.f("ck_content_extractions_failed_consistency"),
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_item_id"],
            ["knowledge_items.id"],
            name=op.f("fk_content_extractions_knowledge_item_id_knowledge_items"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_content_extractions")),
    )
    op.create_index(
        "ix_content_extractions_knowledge_item_id",
        "content_extractions",
        ["knowledge_item_id"],
        unique=False,
    )
    op.create_index(
        "uq_content_extractions_item_type_version_terminal",
        "content_extractions",
        ["knowledge_item_id", "extractor_type", "extractor_version"],
        unique=True,
        postgresql_where=sa.text("status IN ('SUCCESS', 'EMPTY')"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "uq_content_extractions_item_type_version_terminal",
        table_name="content_extractions",
    )
    op.drop_index(
        "ix_content_extractions_knowledge_item_id",
        table_name="content_extractions",
    )
    op.drop_table("content_extractions")
