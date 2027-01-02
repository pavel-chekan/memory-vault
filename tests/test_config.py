from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from memory_vault.config import Settings


def _make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "postgres_password": SecretStr("secret"),
        "telegram_bot_token": SecretStr("token"),
        "storage_access_key": SecretStr("access-key"),
        "storage_secret_key": SecretStr("secret-key"),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_outbox_shutdown_timeout_defaults_to_positive_value() -> None:
    settings = _make_settings()

    assert settings.outbox_shutdown_timeout_seconds == 30.0


def test_outbox_shutdown_timeout_accepts_positive_value() -> None:
    settings = _make_settings(outbox_shutdown_timeout_seconds=5.5)

    assert settings.outbox_shutdown_timeout_seconds == 5.5


@pytest.mark.parametrize("value", [0, -1.0])
def test_outbox_shutdown_timeout_rejects_non_positive_values(value: float) -> None:
    with pytest.raises(ValidationError):
        _make_settings(outbox_shutdown_timeout_seconds=value)


def test_storage_defaults() -> None:
    settings = _make_settings()

    assert settings.storage_endpoint_url == "http://localhost:9000"
    assert settings.storage_bucket == "memory-vault"
    assert settings.storage_region == "us-east-1"
    assert settings.storage_use_path_style is True
    assert settings.storage_connect_timeout_seconds == 5.0
    assert settings.storage_read_timeout_seconds == 30.0
    assert settings.storage_max_attempts == 3
    assert settings.storage_max_object_bytes == 20 * 1024 * 1024
    assert settings.storage_presign_ttl_seconds == 300
    assert settings.storage_ensure_bucket is True
    assert settings.storage_temp_dir is None


def test_storage_credentials_are_required(monkeypatch: pytest.MonkeyPatch) -> None:
    # Settings also reads process env vars and a local .env; isolate from both.
    monkeypatch.delenv("STORAGE_ACCESS_KEY", raising=False)
    monkeypatch.delenv("STORAGE_SECRET_KEY", raising=False)
    base: dict[str, Any] = {
        "postgres_password": SecretStr("secret"),
        "telegram_bot_token": SecretStr("token"),
    }

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            **base,
            storage_secret_key=SecretStr("secret-key"),
        )

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            **base,
            storage_access_key=SecretStr("access-key"),
        )


def test_storage_credentials_are_required_ignores_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".env").write_text(
        "STORAGE_ACCESS_KEY=from-dotenv\nSTORAGE_SECRET_KEY=from-dotenv\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("STORAGE_ACCESS_KEY", raising=False)
    monkeypatch.delenv("STORAGE_SECRET_KEY", raising=False)
    base: dict[str, Any] = {
        "postgres_password": SecretStr("secret"),
        "telegram_bot_token": SecretStr("token"),
    }

    # Sanity check documenting the .env leak this isolation guards against:
    # without _env_file=None the cwd .env satisfies both required fields.
    leaked = Settings(**base)
    assert leaked.storage_access_key.get_secret_value() == "from-dotenv"
    assert leaked.storage_secret_key.get_secret_value() == "from-dotenv"

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            **base,
            storage_secret_key=SecretStr("secret-key"),
        )

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            **base,
            storage_access_key=SecretStr("access-key"),
        )


def test_storage_credentials_are_not_logged() -> None:
    settings = _make_settings()

    assert settings.storage_access_key.get_secret_value() == "access-key"
    assert "secret-key" not in repr(settings)


def test_storage_max_object_bytes_accepts_exact_limit() -> None:
    settings = _make_settings(storage_max_object_bytes=20 * 1024 * 1024)

    assert settings.storage_max_object_bytes == 20 * 1024 * 1024


@pytest.mark.parametrize("value", [0, -1, 20 * 1024 * 1024 + 1])
def test_storage_max_object_bytes_rejects_out_of_bounds(value: int) -> None:
    with pytest.raises(ValidationError):
        _make_settings(storage_max_object_bytes=value)


@pytest.mark.parametrize("value", [1, 3600])
def test_storage_presign_ttl_accepts_bounds(value: int) -> None:
    settings = _make_settings(storage_presign_ttl_seconds=value)

    assert settings.storage_presign_ttl_seconds == value


@pytest.mark.parametrize("value", [0, -1, 3601])
def test_storage_presign_ttl_rejects_out_of_bounds(value: int) -> None:
    with pytest.raises(ValidationError):
        _make_settings(storage_presign_ttl_seconds=value)


@pytest.mark.parametrize("value", [0, -1])
def test_storage_timeouts_reject_non_positive_values(value: float) -> None:
    with pytest.raises(ValidationError):
        _make_settings(storage_connect_timeout_seconds=value)

    with pytest.raises(ValidationError):
        _make_settings(storage_read_timeout_seconds=value)


@pytest.mark.parametrize("value", [0, 11])
def test_storage_max_attempts_bounds(value: int) -> None:
    with pytest.raises(ValidationError):
        _make_settings(storage_max_attempts=value)


def test_telegram_download_timeout_defaults_to_60() -> None:
    settings = _make_settings()

    assert settings.telegram_download_timeout_seconds == 60


@pytest.mark.parametrize("value", [1, 600])
def test_telegram_download_timeout_accepts_bounds(value: int) -> None:
    settings = _make_settings(telegram_download_timeout_seconds=value)

    assert settings.telegram_download_timeout_seconds == value


@pytest.mark.parametrize("value", [0, -1, 601])
def test_telegram_download_timeout_rejects_out_of_bounds(value: int) -> None:
    with pytest.raises(ValidationError):
        _make_settings(telegram_download_timeout_seconds=value)


def test_storage_temp_dir_accepts_path_string() -> None:
    settings = _make_settings(storage_temp_dir="/var/tmp/memory-vault")

    assert settings.storage_temp_dir == Path("/var/tmp/memory-vault")


def test_embedding_settings_defaults() -> None:
    settings = _make_settings()

    assert settings.embedding_provider == "deterministic"
    assert settings.embedding_model is None
    assert settings.embedding_dimensions is None
    assert settings.embedding_model_revision is None
    assert settings.embedding_model_quantization is None
    assert settings.embedding_api_model is None
    assert settings.embedding_api_base_url == "https://api.openai.com/v1"
    assert settings.embedding_api_key is None
    assert settings.embedding_query_instruction == "none"
    assert settings.embedding_batch_size == 32
    assert settings.embedding_max_concurrency == 1
    assert settings.embedding_max_input_chars == 8000
    assert settings.embedding_request_timeout_seconds == 30.0
    assert settings.embedding_max_retries == 2
    assert settings.embedding_retry_base_delay_seconds == 1.0
    assert settings.embedding_retry_max_delay_seconds == 30.0


def test_embedding_settings_accept_local_qwen_example() -> None:
    settings = _make_settings(
        embedding_provider="openai_compatible",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_dimensions=1024,
        embedding_model_revision="rev1",
        embedding_model_quantization="f16",
        embedding_api_base_url="http://localhost:8080/v1",
        embedding_api_key=SecretStr("super-secret-value"),
        embedding_query_instruction="qwen3-retrieval-v1",
        embedding_batch_size=8,
        embedding_request_timeout_seconds=120.0,
        embedding_max_concurrency=1,
        embedding_max_input_chars=8000,
    )
    assert settings.embedding_provider == "openai_compatible"
    assert settings.embedding_model == "Qwen/Qwen3-Embedding-0.6B"
    assert settings.embedding_dimensions == 1024
    assert settings.embedding_api_key is not None
    assert settings.embedding_api_key.get_secret_value() == "super-secret-value"
    assert "super-secret-value" not in repr(settings)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_provider", ""),
        ("embedding_provider", "x" * 65),
        ("embedding_model", ""),
        ("embedding_model", "x" * 129),
        ("embedding_dimensions", 0),
        ("embedding_dimensions", 16001),
        ("embedding_model_revision", ""),
        ("embedding_model_revision", "x" * 129),
        ("embedding_model_quantization", ""),
        ("embedding_model_quantization", "x" * 33),
        ("embedding_api_model", ""),
        ("embedding_api_model", "x" * 129),
        ("embedding_query_instruction", ""),
        ("embedding_batch_size", 0),
        ("embedding_batch_size", 257),
        ("embedding_max_concurrency", 0),
        ("embedding_max_concurrency", 65),
        ("embedding_max_input_chars", 0),
        ("embedding_max_input_chars", 32001),
        ("embedding_request_timeout_seconds", 0),
        ("embedding_request_timeout_seconds", 601),
        ("embedding_max_retries", -1),
        ("embedding_max_retries", 6),
        ("embedding_retry_base_delay_seconds", 0),
        ("embedding_retry_base_delay_seconds", 61),
        ("embedding_retry_max_delay_seconds", 0),
        ("embedding_retry_max_delay_seconds", 301),
    ],
)
def test_embedding_settings_reject_out_of_bounds(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        _make_settings(**{field: value})


@pytest.mark.parametrize(
    "url",
    ["", "ftp://example.com", "not-a-url", "http://", "file:///tmp/x"],
)
def test_embedding_api_base_url_rejects_non_http_values(url: str) -> None:
    with pytest.raises(ValidationError):
        _make_settings(embedding_api_base_url=url)


def test_embedding_api_base_url_rejects_invalid_port() -> None:
    with pytest.raises(ValidationError):
        _make_settings(embedding_api_base_url="http://localhost:notaport/v1")


@pytest.mark.parametrize(
    "url",
    ["http://localhost:8080/v1", "http://localhost/v1", "https://api.example.com/v1"],
)
def test_embedding_api_base_url_accepts_http_and_https(url: str) -> None:
    assert _make_settings(embedding_api_base_url=url).embedding_api_base_url == url


def test_embedding_retry_max_must_be_at_least_base() -> None:
    with pytest.raises(ValidationError):
        _make_settings(
            embedding_retry_base_delay_seconds=10.0,
            embedding_retry_max_delay_seconds=5.0,
        )
    settings = _make_settings(
        embedding_retry_base_delay_seconds=5.0,
        embedding_retry_max_delay_seconds=5.0,
    )
    assert settings.embedding_retry_max_delay_seconds == 5.0
