from typing import Any

import pytest
from pydantic import SecretStr

from memory_vault.config import Settings
from memory_vault.content.embeddings import (
    DEFAULT_EMBEDDING_SPEC,
    QUERY_INSTRUCTIONS,
    DeterministicEmbeddingProvider,
    EmbeddingConfigurationError,
    EmbeddingPipelineConfig,
    EmbeddingSpec,
)
from memory_vault.content.embeddings.openai_compatible import (
    OpenAICompatibleEmbeddingProvider,
)
from memory_vault.services.embedding_provider import (
    build_embedding_runtime,
    resolve_embedding_spec,
)


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "postgres_password": SecretStr("secret"),
        "telegram_bot_token": SecretStr("token"),
        "storage_access_key": SecretStr("access-key"),
        "storage_secret_key": SecretStr("secret-key"),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_deterministic_defaults() -> None:
    spec = resolve_embedding_spec(_settings())
    assert spec == DEFAULT_EMBEDDING_SPEC
    assert spec.spec_hash == DEFAULT_EMBEDDING_SPEC.spec_hash


def test_settings_and_overrides_resolve_spec() -> None:
    settings = _settings(
        embedding_provider="deterministic",
        embedding_model="custom",
        embedding_dimensions=16,
        embedding_model_revision="rev1",
        embedding_model_quantization="q8",
    )
    spec = resolve_embedding_spec(settings)
    assert spec == EmbeddingSpec(
        provider="deterministic",
        model="custom",
        dimensions=16,
        model_revision="rev1",
        model_quantization="q8",
    )
    assert spec.canonical_model == "custom@rev1#q8"

    overridden = resolve_embedding_spec(
        settings,
        provider="openai_compatible",
        model="other",
        dimensions=32,
        model_revision="rev2",
        model_quantization="f16",
    )
    assert overridden.provider == "openai_compatible"
    assert overridden.model == "other"
    assert overridden.dimensions == 32
    assert overridden.model_revision == "rev2"
    assert overridden.model_quantization == "f16"


def test_deterministic_model_and_dimensions_can_be_overridden() -> None:
    settings = _settings(embedding_model="custom", embedding_dimensions=8)
    assert resolve_embedding_spec(settings).model == "custom"
    assert resolve_embedding_spec(settings).dimensions == 8
    assert resolve_embedding_spec(settings, model="m2", dimensions=12) == EmbeddingSpec(
        provider="deterministic",
        model="m2",
        dimensions=12,
    )


def test_openai_compatible_requires_model_and_dimensions() -> None:
    base = _settings(embedding_provider="openai_compatible")
    with pytest.raises(EmbeddingConfigurationError, match="embedding_model"):
        resolve_embedding_spec(base)
    with pytest.raises(EmbeddingConfigurationError, match="embedding_dimensions"):
        resolve_embedding_spec(
            _settings(embedding_provider="openai_compatible", embedding_model="m")
        )
    with pytest.raises(EmbeddingConfigurationError):
        resolve_embedding_spec(
            _settings(embedding_provider="openai_compatible", embedding_dimensions=8)
        )

    spec = resolve_embedding_spec(
        _settings(embedding_provider="openai_compatible"),
        model="Qwen/Qwen3-Embedding-0.6B",
        dimensions=1024,
    )
    assert spec.provider == "openai_compatible"
    assert spec.canonical_model == "Qwen/Qwen3-Embedding-0.6B"


def test_unknown_provider_and_invalid_spec_values_are_configuration_errors() -> None:
    with pytest.raises(EmbeddingConfigurationError, match="unsupported embedding provider"):
        resolve_embedding_spec(_settings(embedding_provider="mystery"))
    with pytest.raises(EmbeddingConfigurationError):
        resolve_embedding_spec(_settings(), model="")
    with pytest.raises(EmbeddingConfigurationError):
        resolve_embedding_spec(_settings(), dimensions=0)
    with pytest.raises(EmbeddingConfigurationError):
        resolve_embedding_spec(_settings(), model="x" * 128, model_revision="r")


def test_identity_fields_change_spec_hash() -> None:
    base = EmbeddingSpec(model="m", dimensions=8)
    variants = [
        EmbeddingSpec(provider="other", model="m", dimensions=8),
        EmbeddingSpec(model="m2", dimensions=8),
        EmbeddingSpec(model="m", dimensions=9),
        EmbeddingSpec(model="m", dimensions=8, model_revision="r"),
        EmbeddingSpec(model="m", dimensions=8, model_quantization="q"),
    ]
    assert len({base.spec_hash, *(variant.spec_hash for variant in variants)}) == 6


def test_build_runtime_deterministic_copies_pipeline_config() -> None:
    settings = _settings(
        embedding_batch_size=4,
        embedding_request_timeout_seconds=12.5,
        embedding_max_retries=3,
        embedding_retry_base_delay_seconds=0.5,
        embedding_retry_max_delay_seconds=4.0,
        embedding_max_concurrency=2,
        embedding_max_input_chars=1000,
    )
    provider, config = build_embedding_runtime(settings)

    assert isinstance(provider, DeterministicEmbeddingProvider)
    assert provider.spec == DEFAULT_EMBEDDING_SPEC
    assert config == EmbeddingPipelineConfig(
        batch_size=4,
        request_timeout_seconds=12.5,
        max_retries=3,
        retry_base_delay_seconds=0.5,
        retry_max_delay_seconds=4.0,
        max_concurrency=2,
        max_input_chars=1000,
    )


def test_build_runtime_openai_compatible_without_api_key() -> None:
    settings = _settings(
        embedding_provider="openai_compatible",
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_dimensions=1024,
        embedding_api_base_url="http://localhost:8080/v1",
        embedding_query_instruction="qwen3-retrieval-v1",
    )
    provider, config = build_embedding_runtime(settings)

    assert isinstance(provider, OpenAICompatibleEmbeddingProvider)
    assert provider.spec.provider == "openai_compatible"
    assert provider.spec.model == "Qwen/Qwen3-Embedding-0.6B"
    assert provider.spec.dimensions == 1024
    assert provider._query_instruction is QUERY_INSTRUCTIONS["qwen3-retrieval-v1"]
    assert config == EmbeddingPipelineConfig()


def test_build_runtime_rejects_unknown_query_instruction() -> None:
    settings = _settings(
        embedding_provider="openai_compatible",
        embedding_model="m",
        embedding_dimensions=8,
        embedding_query_instruction="unknown-slug",
    )
    with pytest.raises(EmbeddingConfigurationError, match="unknown embedding query instruction"):
        build_embedding_runtime(settings)


@pytest.mark.parametrize(
    "base_url",
    ["ftp://bad", "http://localhost:notaport/v1", "not-a-url"],
)
def test_build_runtime_rejects_invalid_base_url(base_url: str) -> None:
    settings = _settings(
        embedding_provider="openai_compatible",
        embedding_model="m",
        embedding_dimensions=8,
    )
    invalid = settings.model_copy(update={"embedding_api_base_url": base_url})
    with pytest.raises(EmbeddingConfigurationError, match="embedding_api_base_url"):
        build_embedding_runtime(invalid)


@pytest.mark.parametrize(
    "base_url",
    ["http://localhost:8080/v1", "http://localhost/v1", "https://api.example.com/v1"],
)
def test_build_runtime_accepts_valid_base_urls(base_url: str) -> None:
    settings = _settings(
        embedding_provider="openai_compatible",
        embedding_model="m",
        embedding_dimensions=8,
        embedding_api_base_url=base_url,
    )
    provider, _config = build_embedding_runtime(settings)
    assert isinstance(provider, OpenAICompatibleEmbeddingProvider)


def test_api_key_is_optional_and_never_in_repr() -> None:
    settings = _settings(embedding_api_key=SecretStr("super-secret"))
    assert settings.embedding_api_key is not None
    assert settings.embedding_api_key.get_secret_value() == "super-secret"
    assert "super-secret" not in repr(settings)
    provider, _config = build_embedding_runtime(settings)
    assert isinstance(provider, DeterministicEmbeddingProvider)

    no_key = _settings()
    assert no_key.embedding_api_key is None
