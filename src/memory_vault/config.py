from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Memory Vault"
    debug: bool = False

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "memory_vault"
    postgres_user: str = "memory_vault"
    postgres_password: SecretStr

    telegram_bot_token: SecretStr
    # Total per-file download timeout for Telegram documents. 60s covers a
    # 20 MiB file on a slow (~350 KiB/s) link; aiogram's 30s default is tight.
    telegram_download_timeout_seconds: int = Field(default=60, gt=0, le=600)

    storage_endpoint_url: str = "http://localhost:9000"
    storage_bucket: str = "memory-vault"
    storage_region: str = "us-east-1"
    storage_access_key: SecretStr
    storage_secret_key: SecretStr
    storage_use_path_style: bool = True
    storage_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    storage_read_timeout_seconds: float = Field(default=30.0, gt=0)
    storage_max_attempts: int = Field(default=3, ge=1, le=10)
    storage_max_object_bytes: int = Field(default=20 * 1024 * 1024, gt=0, le=20 * 1024 * 1024)
    storage_presign_ttl_seconds: int = Field(default=300, gt=0, le=3600)
    storage_ensure_bucket: bool = True
    storage_temp_dir: Path | None = None

    outbox_worker_enabled: bool = False
    outbox_batch_size: int = 10
    outbox_lease_duration_seconds: int = 60
    outbox_heartbeat_interval_seconds: float | None = None
    outbox_poll_interval: float = 1.0
    outbox_handler_timeout_seconds: float | None = None
    outbox_shutdown_timeout_seconds: float = Field(default=30.0, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
