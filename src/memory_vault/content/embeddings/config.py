"""Embedding pipeline runtime configuration."""

import math
from dataclasses import dataclass


def _validate_positive_number(
    name: str,
    value: object,
    *,
    maximum: float,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a finite number greater than zero")
    if numeric > maximum:
        raise ValueError(f"{name} must be at most {maximum:g}")


@dataclass(frozen=True, slots=True)
class EmbeddingPipelineConfig:
    batch_size: int = 32
    request_timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_base_delay_seconds: float = 1.0
    retry_max_delay_seconds: float = 30.0
    max_concurrency: int = 1
    max_input_chars: int = 8000

    def __post_init__(self) -> None:
        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool):
            raise ValueError("batch_size must be an integer")
        if not (1 <= self.batch_size <= 256):
            raise ValueError("batch_size must be between 1 and 256")
        _validate_positive_number(
            "request_timeout_seconds",
            self.request_timeout_seconds,
            maximum=600,
        )
        if not isinstance(self.max_retries, int) or isinstance(self.max_retries, bool):
            raise ValueError("max_retries must be an integer")
        if not (0 <= self.max_retries <= 5):
            raise ValueError("max_retries must be between 0 and 5")
        _validate_positive_number(
            "retry_base_delay_seconds",
            self.retry_base_delay_seconds,
            maximum=60,
        )
        _validate_positive_number(
            "retry_max_delay_seconds",
            self.retry_max_delay_seconds,
            maximum=300,
        )
        if self.retry_max_delay_seconds < self.retry_base_delay_seconds:
            raise ValueError("retry_max_delay_seconds must be at least retry_base_delay_seconds")
        if not isinstance(self.max_concurrency, int) or isinstance(self.max_concurrency, bool):
            raise ValueError("max_concurrency must be an integer")
        if not (1 <= self.max_concurrency <= 64):
            raise ValueError("max_concurrency must be between 1 and 64")
        if not isinstance(self.max_input_chars, int) or isinstance(self.max_input_chars, bool):
            raise ValueError("max_input_chars must be an integer")
        if not (1 <= self.max_input_chars <= 32000):
            raise ValueError("max_input_chars must be between 1 and 32000")
