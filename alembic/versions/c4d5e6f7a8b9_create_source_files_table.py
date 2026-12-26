"""create source_files table

Revision ID: c4d5e6f7a8b9
Revises: 3f9c2b71d8a4
Create Date: 2026-12-19 00:00:00.000000

Adds the additive source-file storage metadata table. Objects themselves live
in private S3-compatible storage; rows track their lifecycle and integrity.

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c4d5e6f7a8b9"
down_revision: str | Sequence[str] | None = "3f9c2b71d8a4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "source_files",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("telegram_update_id", sa.BigInteger(), nullable=False),
        sa.Column("telegram_chat_id", sa.BigInteger(), nullable=False),
        sa.Column("telegram_message_id", sa.BigInteger(), nullable=False),
        sa.Column("telegram_file_id", sa.String(length=256), nullable=False),
        sa.Column("telegram_file_unique_id", sa.String(length=64), nullable=False),
        sa.Column("original_filename", sa.Text(), nullable=True),
        sa.Column("declared_mime_type", sa.String(length=128), nullable=True),
        sa.Column("declared_size_bytes", sa.BigInteger(), nullable=True),
        sa.Column("detected_mime_type", sa.String(length=128), nullable=True),
        sa.Column("actual_size_bytes", sa.BigInteger(), nullable=True),
        sa.Column("sha256", sa.String(length=64), nullable=True),
        sa.Column("storage_key", sa.String(length=512), nullable=False),
        sa.Column(
            "status",
            sa.String(length=16),
            server_default=sa.text("'PENDING'"),
            nullable=False,
        ),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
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
            "declared_size_bytes IS NULL OR ("
            "declared_size_bytes > 0 AND "
            "declared_size_bytes <= 2147483648)",
            name=op.f("ck_source_files_declared_size_valid"),
        ),
        sa.CheckConstraint(
            "actual_size_bytes IS NULL OR ("
            "actual_size_bytes > 0 AND "
            "actual_size_bytes <= 20971520)",
            name=op.f("ck_source_files_actual_size_valid"),
        ),
        sa.CheckConstraint(
            "sha256 IS NULL OR sha256 ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_source_files_sha256_valid"),
        ),
        sa.CheckConstraint(
            "status <> 'STORED' OR ("
            "sha256 IS NOT NULL AND actual_size_bytes IS NOT NULL "
            "AND detected_mime_type IS NOT NULL "
            "AND error_code IS NULL AND error_message IS NULL)",
            name=op.f("ck_source_files_stored_consistency"),
        ),
        sa.CheckConstraint(
            "status <> 'FAILED' OR error_code IS NOT NULL",
            name=op.f("ck_source_files_failed_has_error_code"),
        ),
        sa.CheckConstraint(
            "status = 'FAILED' OR (error_code IS NULL AND error_message IS NULL)",
            name=op.f("ck_source_files_errors_only_when_failed"),
        ),
        sa.CheckConstraint(
            "status <> 'FAILED' OR ("
            "sha256 IS NULL AND actual_size_bytes IS NULL "
            "AND detected_mime_type IS NULL)",
            name=op.f("ck_source_files_failed_is_empty"),
        ),
        sa.CheckConstraint(
            "status <> 'PENDING' OR ("
            "sha256 IS NULL AND actual_size_bytes IS NULL "
            "AND detected_mime_type IS NULL "
            "AND error_code IS NULL AND error_message IS NULL)",
            name=op.f("ck_source_files_pending_is_empty"),
        ),
        sa.CheckConstraint(
            "storage_key <> ''",
            name=op.f("ck_source_files_storage_key_non_empty"),
        ),
        sa.CheckConstraint(
            "status IN ('PENDING', 'STORED', 'FAILED')",
            name=op.f("ck_source_files_source_file_status"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_source_files_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_source_files")),
        sa.UniqueConstraint(
            "telegram_update_id",
            name=op.f("uq_source_files_telegram_update_id"),
        ),
        sa.UniqueConstraint(
            "telegram_chat_id",
            "telegram_message_id",
            name=op.f("uq_source_files_chat_message"),
        ),
        sa.UniqueConstraint(
            "storage_key",
            name=op.f("uq_source_files_storage_key"),
        ),
    )
    op.create_index(
        "ix_source_files_user_id_created_at",
        "source_files",
        ["user_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_source_files_user_id_telegram_file_unique_id",
        "source_files",
        ["user_id", "telegram_file_unique_id"],
        unique=False,
    )
    op.create_index(
        "ix_source_files_pending_updated_at",
        "source_files",
        ["updated_at"],
        unique=False,
        postgresql_where=sa.text("status = 'PENDING'"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "ix_source_files_pending_updated_at",
        table_name="source_files",
    )
    op.drop_index(
        "ix_source_files_user_id_telegram_file_unique_id",
        table_name="source_files",
    )
    op.drop_index(
        "ix_source_files_user_id_created_at",
        table_name="source_files",
    )
    op.drop_table("source_files")
