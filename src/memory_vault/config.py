from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def validate_embedding_api_base_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("embedding_api_base_url must be an http(s) URL")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("embedding_api_base_url must have a valid port") from exc
    return value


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

    embedding_provider: str = Field(default="deterministic", min_length=1, max_length=64)
    embedding_model: str | None = Field(default=None, min_length=1, max_length=128)
    embedding_dimensions: int | None = Field(default=None, ge=1, le=16000)
    embedding_model_revision: str | None = Field(default=None, min_length=1, max_length=128)
    embedding_model_quantization: str | None = Field(default=None, min_length=1, max_length=32)
    embedding_api_model: str | None = Field(default=None, min_length=1, max_length=128)
    embedding_api_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: SecretStr | None = None
    embedding_query_instruction: str = Field(default="none", min_length=1)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    embedding_max_concurrency: int = Field(default=1, ge=1, le=64)
    embedding_max_input_chars: int = Field(default=8000, ge=1, le=32000)
    embedding_request_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    embedding_max_retries: int = Field(default=2, ge=0, le=5)
    embedding_retry_base_delay_seconds: float = Field(default=1.0, gt=0, le=60)
    embedding_retry_max_delay_seconds: float = Field(default=30.0, gt=0, le=300)

    @field_validator("embedding_api_base_url")
    @classmethod
    def _validate_embedding_api_base_url(cls, value: str) -> str:
        return validate_embedding_api_base_url(value)

    @model_validator(mode="after")
    def _validate_embedding_retry_delays(self) -> Settings:
        if self.embedding_retry_max_delay_seconds < self.embedding_retry_base_delay_seconds:
            raise ValueError(
                "embedding_retry_max_delay_seconds must be at least "
                "embedding_retry_base_delay_seconds"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
