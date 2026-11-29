"""decouple knowledge_items from saved_messages

Revision ID: 797f2e81e9c5
Revises: 43db713e0265
Create Date: 2026-11-29 15:05:50.409530

Decouples knowledge_items from saved_messages:
- drops the foreign key on source_id (soft reference; the source adapter
  mints a globally unique UUID and owns referential integrity)
- drops the source_type server default (source_type is now required)
- recreates the source-type CHECK to accept TELEGRAM_MESSAGE, URL, PDF, AUDIO
- widens the unique constraint to (user_id, source_type, source_id)

Downgrade is destructive once non-Telegram rows exist: non-Telegram rows are
deleted, and remaining rows must satisfy the narrower key (duplicates are
collapsed) and reference source_id values present in saved_messages.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "797f2e81e9c5"
down_revision: str | Sequence[str] | None = "43db713e0265"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_SOURCE_TYPE_CHECK = "ck_knowledge_items_knowledge_item_source_type"
_OLD_UNIQUE = "uq_knowledge_items_source_type_source_id"
_NEW_UNIQUE = "uq_knowledge_items_user_id_source_type_source_id"
_FK = "fk_knowledge_items_source_id_saved_messages"


def upgrade() -> None:
    """Upgrade schema."""
    op.execute(f"ALTER TABLE knowledge_items DROP CONSTRAINT {_FK}")
    op.alter_column("knowledge_items", "source_type", server_default=None)
    op.execute(f"ALTER TABLE knowledge_items DROP CONSTRAINT {_SOURCE_TYPE_CHECK}")
    op.execute(
        f"ALTER TABLE knowledge_items ADD CONSTRAINT {_SOURCE_TYPE_CHECK} "
        "CHECK (source_type IN ('TELEGRAM_MESSAGE', 'URL', 'PDF', 'AUDIO'))"
    )
    op.execute(f"ALTER TABLE knowledge_items DROP CONSTRAINT {_OLD_UNIQUE}")
    op.execute(
        f"ALTER TABLE knowledge_items ADD CONSTRAINT {_NEW_UNIQUE} "
        "UNIQUE (user_id, source_type, source_id)"
    )


def downgrade() -> None:
    """Downgrade schema. Destructive: deletes non-Telegram rows and
    collapses duplicate rows under the narrower key. Requires remaining
    source_id values to exist in saved_messages."""
    op.execute("DELETE FROM knowledge_items WHERE source_type <> 'TELEGRAM_MESSAGE'")
    op.execute(
        """
        DELETE FROM knowledge_items a
        USING knowledge_items b
        WHERE a.source_type = b.source_type
          AND a.source_id = b.source_id
          AND a.id > b.id
        """
    )
    op.execute(f"ALTER TABLE knowledge_items DROP CONSTRAINT {_NEW_UNIQUE}")
    op.execute(
        f"ALTER TABLE knowledge_items ADD CONSTRAINT {_OLD_UNIQUE} UNIQUE (source_type, source_id)"
    )
    op.execute(f"ALTER TABLE knowledge_items DROP CONSTRAINT {_SOURCE_TYPE_CHECK}")
    op.execute(
        f"ALTER TABLE knowledge_items ADD CONSTRAINT {_SOURCE_TYPE_CHECK} "
        "CHECK (source_type IN ('TELEGRAM_MESSAGE'))"
    )
    op.alter_column(
        "knowledge_items",
        "source_type",
        server_default=sa.text("'TELEGRAM_MESSAGE'"),
    )
    op.execute(
        f"ALTER TABLE knowledge_items ADD CONSTRAINT {_FK} "
        "FOREIGN KEY (source_id) REFERENCES saved_messages(id) ON DELETE CASCADE"
    )
