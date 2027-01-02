"""Pure embeddings domain contracts; deliberately no httpx/provider-client imports."""

from memory_vault.content.embeddings.config import EmbeddingPipelineConfig
from memory_vault.content.embeddings.deterministic import DeterministicEmbeddingProvider
from memory_vault.content.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingIncompleteSetError,
    EmbeddingInputTooLongError,
    EmbeddingInvalidResponseError,
    EmbeddingOutputValidationError,
    EmbeddingProviderRejectedError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    RetryableEmbeddingError,
    TerminalEmbeddingError,
)
from memory_vault.content.embeddings.instructions import (
    QUERY_INSTRUCTIONS,
    QueryInstruction,
)
from memory_vault.content.embeddings.protocol import (
    EmbeddingProvider,
    EmbeddingPurpose,
)
from memory_vault.content.embeddings.query import embed_query_vector
from memory_vault.content.embeddings.spec import (
    DEFAULT_EMBEDDING_SPEC,
    EmbeddingSpec,
)
from memory_vault.content.embeddings.validation import (
    validate_embeddings,
    validate_query_vector,
)

__all__ = [
    "DEFAULT_EMBEDDING_SPEC",
    "QUERY_INSTRUCTIONS",
    "DeterministicEmbeddingProvider",
    "EmbeddingConfigurationError",
    "EmbeddingError",
    "EmbeddingIncompleteSetError",
    "EmbeddingInputTooLongError",
    "EmbeddingInvalidResponseError",
    "EmbeddingOutputValidationError",
    "EmbeddingPipelineConfig",
    "EmbeddingProvider",
    "EmbeddingProviderRejectedError",
    "EmbeddingPurpose",
    "EmbeddingRateLimitError",
    "EmbeddingSpec",
    "EmbeddingTimeoutError",
    "EmbeddingUnavailableError",
    "QueryInstruction",
    "RetryableEmbeddingError",
    "TerminalEmbeddingError",
    "embed_query_vector",
    "validate_embeddings",
    "validate_query_vector",
]
