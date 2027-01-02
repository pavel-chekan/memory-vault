"""Centralized embedding output and query-vector validation."""

import math
from collections.abc import Sequence

from memory_vault.content.embeddings.errors import EmbeddingOutputValidationError


def _is_numeric(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _to_finite_float(value: object) -> float | None:
    if not _is_numeric(value):
        return None
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except OverflowError, TypeError, ValueError:
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def validate_embeddings(
    raw: object,
    *,
    expected_count: int,
    dimensions: int,
) -> list[tuple[float, ...]]:
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise EmbeddingOutputValidationError(
            f"expected {expected_count} embeddings, got a non-sequence response"
        )
    if len(raw) != expected_count:
        raise EmbeddingOutputValidationError(
            f"expected {expected_count} embeddings, got {len(raw)}"
        )
    result: list[tuple[float, ...]] = []
    for index, item in enumerate(raw):
        if isinstance(item, (str, bytes, bytearray)) or not isinstance(item, Sequence):
            raise EmbeddingOutputValidationError(f"embedding {index} is not a numeric sequence")
        if len(item) != dimensions:
            raise EmbeddingOutputValidationError(
                f"embedding {index} has {len(item)} dimensions, expected {dimensions}"
            )
        values: list[float] = []
        for component in item:
            numeric = _to_finite_float(component)
            if numeric is None:
                raise EmbeddingOutputValidationError(
                    f"embedding {index} contains a non-finite or non-numeric value"
                )
            values.append(numeric)
        result.append(tuple(values))
    return result


def validate_query_vector(values: object, dimensions: int) -> list[float]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValueError("query embedding must be a numeric sequence")
    if len(values) != dimensions:
        raise ValueError(f"query embedding has {len(values)} dimensions, expected {dimensions}")
    result: list[float] = []
    for component in values:
        numeric = _to_finite_float(component)
        if numeric is None:
            raise ValueError("query embedding contains a non-finite or non-numeric value")
        result.append(numeric)
    return result
