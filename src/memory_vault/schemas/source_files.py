from pydantic import BaseModel, Field

from memory_vault.schemas.users import TelegramUserCreate

# Telegram's hard upper bound on document sizes (2 GiB). Larger values are
# rejected at the API boundary; the bot cannot infer an absent size.
MAX_DECLARED_SOURCE_FILE_BYTES = 2 * 1024 * 1024 * 1024


class TelegramDocumentCreate(BaseModel):
    telegram_update_id: int = Field(gt=0)
    # No positivity check: group and channel chat ids are negative.
    telegram_chat_id: int
    telegram_message_id: int = Field(gt=0)
    file_id: str = Field(min_length=1, max_length=256)
    file_unique_id: str = Field(min_length=1, max_length=64)
    original_filename: str | None = None
    declared_mime_type: str | None = Field(default=None, max_length=128)
    declared_size_bytes: int | None = Field(
        default=None,
        gt=0,
        le=MAX_DECLARED_SOURCE_FILE_BYTES,
    )
    user: TelegramUserCreate
