import pytest
from pydantic import SecretStr

from fakes.embeddings import FakeEmbeddingProvider
from memory_vault.content.embeddings import (
    DeterministicEmbeddingProvider,
    EmbeddingInputTooLongError,
    EmbeddingPurpose,
    EmbeddingSpec,
    embed_query_vector,
)


async def test_embed_query_vector_uses_query_purpose_and_validates() -> None:
    provider = FakeEmbeddingProvider(EmbeddingSpec(dimensions=2))
    vector = await embed_query_vector(provider, "hello")
    assert len(vector) == 2
    assert provider.calls[0].purpose is EmbeddingPurpose.QUERY
    assert provider.calls[0].texts == ["hello"]


async def test_embed_query_vector_rejects_too_long_text() -> None:
    provider = FakeEmbeddingProvider(EmbeddingSpec(dimensions=2))
    with pytest.raises(EmbeddingInputTooLongError) as exc_info:
        await embed_query_vector(provider, "x" * 11, max_input_chars=10)
    assert exc_info.value.code == "EMBEDDING_INPUT_TOO_LONG"
    assert provider.calls == []


async def test_embed_query_vector_rejects_invalid_provider_output() -> None:
    provider = FakeEmbeddingProvider(
        EmbeddingSpec(dimensions=2),
        responses=[[[1.0]]],
    )
    with pytest.raises(Exception) as exc_info:
        await embed_query_vector(provider, "hello")
    assert "EMBEDDING_OUTPUT_INVALID" in str(exc_info.value)


async def test_embed_query_vector_deterministic_provider_roundtrip() -> None:
    provider = DeterministicEmbeddingProvider(EmbeddingSpec(dimensions=4))
    vector = await embed_query_vector(provider, "hello")
    assert len(vector) == 4


def test_secret_str_is_not_in_repr() -> None:
    secret = SecretStr("super-secret-key")
    assert "super-secret-key" not in repr(secret)
