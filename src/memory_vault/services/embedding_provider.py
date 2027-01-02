"""Runtime resolution of embedding provider and pipeline configuration."""

from memory_vault.config import Settings, validate_embedding_api_base_url
from memory_vault.content.embeddings import (
    DEFAULT_EMBEDDING_SPEC,
    QUERY_INSTRUCTIONS,
    DeterministicEmbeddingProvider,
    EmbeddingConfigurationError,
    EmbeddingPipelineConfig,
    EmbeddingProvider,
    EmbeddingSpec,
)
from memory_vault.content.embeddings.openai_compatible import (
    OpenAICompatibleEmbeddingProvider,
)

DETERMINISTIC_PROVIDER = "deterministic"
OPENAI_COMPATIBLE_PROVIDER = "openai_compatible"


def resolve_embedding_spec(
    settings: Settings,
    *,
    provider: str | None = None,
    model: str | None = None,
    dimensions: int | None = None,
    model_revision: str | None = None,
    model_quantization: str | None = None,
) -> EmbeddingSpec:
    resolved_provider = provider if provider is not None else settings.embedding_provider
    resolved_model = model if model is not None else settings.embedding_model
    resolved_dimensions = dimensions if dimensions is not None else settings.embedding_dimensions
    resolved_revision = (
        model_revision if model_revision is not None else settings.embedding_model_revision
    )
    resolved_quantization = (
        model_quantization
        if model_quantization is not None
        else settings.embedding_model_quantization
    )

    if resolved_provider == DETERMINISTIC_PROVIDER:
        if resolved_model is None:
            resolved_model = DEFAULT_EMBEDDING_SPEC.model
        if resolved_dimensions is None:
            resolved_dimensions = DEFAULT_EMBEDDING_SPEC.dimensions
    elif resolved_provider == OPENAI_COMPATIBLE_PROVIDER:
        if resolved_model is None or resolved_dimensions is None:
            raise EmbeddingConfigurationError(
                "openai_compatible embeddings require embedding_model and embedding_dimensions"
            )
    else:
        raise EmbeddingConfigurationError(f"unsupported embedding provider {resolved_provider!r}")

    try:
        return EmbeddingSpec(
            provider=resolved_provider,
            model=resolved_model,
            dimensions=resolved_dimensions,
            model_revision=resolved_revision,
            model_quantization=resolved_quantization,
        )
    except (TypeError, ValueError) as exc:
        raise EmbeddingConfigurationError(f"invalid embedding spec: {exc}") from exc


def build_embedding_runtime(
    settings: Settings,
) -> tuple[EmbeddingProvider, EmbeddingPipelineConfig]:
    spec = resolve_embedding_spec(settings)
    try:
        config = EmbeddingPipelineConfig(
            batch_size=settings.embedding_batch_size,
            request_timeout_seconds=settings.embedding_request_timeout_seconds,
            max_retries=settings.embedding_max_retries,
            retry_base_delay_seconds=settings.embedding_retry_base_delay_seconds,
            retry_max_delay_seconds=settings.embedding_retry_max_delay_seconds,
            max_concurrency=settings.embedding_max_concurrency,
            max_input_chars=settings.embedding_max_input_chars,
        )
    except (TypeError, ValueError) as exc:
        raise EmbeddingConfigurationError(
            f"invalid embedding pipeline configuration: {exc}"
        ) from exc

    if spec.provider == DETERMINISTIC_PROVIDER:
        return DeterministicEmbeddingProvider(spec), config

    if spec.provider == OPENAI_COMPATIBLE_PROVIDER:
        slug = settings.embedding_query_instruction
        if slug not in QUERY_INSTRUCTIONS:
            raise EmbeddingConfigurationError(f"unknown embedding query instruction {slug!r}")
        instruction = QUERY_INSTRUCTIONS[slug]
        try:
            validate_embedding_api_base_url(settings.embedding_api_base_url)
        except ValueError as exc:
            raise EmbeddingConfigurationError(str(exc)) from exc
        provider = OpenAICompatibleEmbeddingProvider(
            spec,
            base_url=settings.embedding_api_base_url,
            api_key=settings.embedding_api_key,
            api_model=settings.embedding_api_model,
            query_instruction=instruction,
            request_timeout_seconds=settings.embedding_request_timeout_seconds,
        )
        return provider, config

    raise EmbeddingConfigurationError(f"unsupported embedding provider {spec.provider!r}")
