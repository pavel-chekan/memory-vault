import math

import pytest

from memory_vault.content.embeddings import (
    EmbeddingOutputValidationError,
    validate_embeddings,
    validate_query_vector,
)


def test_valid_embeddings_return_float_tuples() -> None:
    result = validate_embeddings([[0, 1.5], [2, -3]], expected_count=2, dimensions=2)
    assert result == [(0.0, 1.5), (2.0, -3.0)]
    assert all(isinstance(value, float) for vector in result for value in vector)


@pytest.mark.parametrize(
    ("raw", "message_part"),
    [
        ("not-a-sequence", "non-sequence"),
        (b"bytes", "non-sequence"),
        ({"embedding": [1.0]}, "non-sequence"),
        (iter([[1.0], [2.0]]), "non-sequence"),
        ([[1.0, 2.0], (value for value in (1.0, 2.0))], "embedding 1 is not a numeric sequence"),
        ([[1.0]], "expected 2 embeddings, got 1"),
        ([[1.0], [2.0], [3.0]], "expected 2 embeddings, got 3"),
        (["bad", [1.0]], "embedding 0 is not a numeric sequence"),
        ([[1.0, 2.0], [1.0]], "embedding 1 has 1 dimensions"),
        ([[True, 1.0], [1.0, 1.0]], "embedding 0 contains a non-finite or non-numeric"),
        ([[float("nan"), 1.0], [1.0, 1.0]], "embedding 0 contains a non-finite"),
        ([[float("inf"), 1.0], [1.0, 1.0]], "embedding 0 contains a non-finite"),
        ([[10**400, 1.0], [1.0, 1.0]], "embedding 0 contains a non-finite"),
        ([[None, 1.0], [1.0, 1.0]], "embedding 0 contains a non-finite"),
    ],
)
def test_validate_embeddings_rejects_invalid_shapes_and_values(
    raw: object,
    message_part: str,
) -> None:
    with pytest.raises(EmbeddingOutputValidationError) as exc_info:
        validate_embeddings(raw, expected_count=2, dimensions=2)
    assert exc_info.value.code == "EMBEDDING_OUTPUT_INVALID"
    assert message_part in (exc_info.value.message or "")


def test_validation_message_contains_no_input_values() -> None:
    secret = 12345.6789
    with pytest.raises(EmbeddingOutputValidationError) as exc_info:
        validate_embeddings([[secret, float("nan")]], expected_count=1, dimensions=2)
    message = str(exc_info.value)
    assert str(secret) not in message
    assert "nan" not in message.lower()


def test_validate_query_vector_accepts_and_rejects() -> None:
    assert validate_query_vector([0, 2.5], 2) == [0.0, 2.5]
    for raw in (
        "bad",
        [1.0],
        [True, 1.0],
        [math.inf, 1.0],
        [1.0, 2.0, 3.0],
        {1.0, 2.0},
    ):
        with pytest.raises(ValueError):
            validate_query_vector(raw, 2)
