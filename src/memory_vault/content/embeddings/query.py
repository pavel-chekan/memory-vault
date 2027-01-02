"""Query embedding helper."""

from memory_vault.content.embeddings.errors import EmbeddingInputTooLongError
from memory_vault.content.embeddings.protocol import EmbeddingProvider, EmbeddingPurpose
from memory_vault.content.embeddings.validation import validate_embeddings


async def embed_query_vector(
    provider: EmbeddingProvider,
    text: str,
    *,
    max_input_chars: int = 8000,
) -> list[float]:
    if len(text) > max_input_chars:
        raise EmbeddingInputTooLongError(f"query exceeds max_input_chars ({max_input_chars})")
    raw = await provider.embed([text], purpose=EmbeddingPurpose.QUERY)
    vectors = validate_embeddings(
        raw,
        expected_count=1,
        dimensions=provider.spec.dimensions,
    )
    return list(vectors[0])
