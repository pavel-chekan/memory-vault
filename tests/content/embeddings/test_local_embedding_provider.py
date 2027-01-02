"""Gated live test against a locally served OpenAI-compatible embedding endpoint.

Never downloads a model and never runs unless ``LOCAL_EMBEDDING_BASE_URL`` is
set. See README for TEI / llama.cpp / Ollama setup instructions.
"""

import math
import os

import pytest
from pydantic import SecretStr

from memory_vault.content.embeddings import (
    QUERY_INSTRUCTIONS,
    EmbeddingPurpose,
    EmbeddingSpec,
    embed_query_vector,
    validate_embeddings,
)
from memory_vault.content.embeddings.openai_compatible import (
    OpenAICompatibleEmbeddingProvider,
)


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm)


@pytest.mark.local_embedding
async def test_local_qwen_embeddings_end_to_end() -> None:
    base_url = os.getenv("LOCAL_EMBEDDING_BASE_URL")
    if not base_url:
        pytest.skip("LOCAL_EMBEDDING_BASE_URL is not set")

    model = os.getenv("LOCAL_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    dimensions = int(os.getenv("LOCAL_EMBEDDING_DIMENSIONS", "1024"))
    api_model = os.getenv("LOCAL_EMBEDDING_API_MODEL")
    api_key = os.getenv("LOCAL_EMBEDDING_API_KEY")

    spec = EmbeddingSpec(
        provider="openai_compatible",
        model=model,
        dimensions=dimensions,
    )
    provider = OpenAICompatibleEmbeddingProvider(
        spec,
        base_url=base_url,
        api_key=SecretStr(api_key) if api_key else None,
        api_model=api_model,
        query_instruction=QUERY_INSTRUCTIONS["qwen3-retrieval-v1"],
        request_timeout_seconds=120.0,
    )
    documents = [
        "The capital of France is Paris, a city on the Seine.",
        "Bananas are yellow tropical fruit rich in potassium.",
        "PostgreSQL is a relational database with pgvector support.",
    ]
    raw_documents = await provider.embed(documents, purpose=EmbeddingPurpose.DOCUMENT)
    document_vectors = [
        list(vector)
        for vector in validate_embeddings(
            raw_documents,
            expected_count=len(documents),
            dimensions=dimensions,
        )
    ]
    for vector in document_vectors:
        assert len(vector) == dimensions
        assert all(math.isfinite(value) for value in vector)
    assert document_vectors[0] != document_vectors[1]
    assert document_vectors[1] != document_vectors[2]

    query_vector = await embed_query_vector(provider, "What is the capital of France?")
    assert len(query_vector) == dimensions
    assert all(math.isfinite(value) for value in query_vector)

    similarities = [_cosine(query_vector, vector) for vector in document_vectors]
    assert similarities[0] > similarities[1]
    assert similarities[0] > similarities[2]
