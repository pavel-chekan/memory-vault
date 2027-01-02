import math

from memory_vault.content.embeddings import (
    DeterministicEmbeddingProvider,
    EmbeddingPurpose,
    EmbeddingSpec,
)


async def test_deterministic_provider_is_stable_nonzero_and_finite() -> None:
    spec = EmbeddingSpec(provider="deterministic", model="m", dimensions=16)
    provider = DeterministicEmbeddingProvider(spec)

    first = await provider.embed(["alpha", "beta"])
    again = await provider.embed(["alpha", "beta"])

    assert first == again
    assert len(first) == 2
    for vector in first:
        assert len(vector) == 16
        assert all(isinstance(value, float) for value in vector)
        assert all(math.isfinite(value) for value in vector)
        assert any(value != 0.0 for value in vector)


async def test_deterministic_provider_changes_with_model_and_dimensions() -> None:
    text = "same text"
    base = DeterministicEmbeddingProvider(EmbeddingSpec(model="m1", dimensions=8))
    other_model = DeterministicEmbeddingProvider(EmbeddingSpec(model="m2", dimensions=8))
    other_dims = DeterministicEmbeddingProvider(EmbeddingSpec(model="m1", dimensions=9))

    base_vector = (await base.embed([text]))[0]
    model_vector = (await other_model.embed([text]))[0]
    dims_vector = (await other_dims.embed([text]))[0]

    assert list(base_vector) != list(model_vector)
    assert len(dims_vector) == 9
    assert list(dims_vector)[:8] != list(base_vector)


async def test_deterministic_provider_ignores_purpose() -> None:
    provider = DeterministicEmbeddingProvider(EmbeddingSpec(dimensions=8))
    document = await provider.embed(["text"], purpose=EmbeddingPurpose.DOCUMENT)
    query = await provider.embed(["text"], purpose=EmbeddingPurpose.QUERY)
    assert document == query
