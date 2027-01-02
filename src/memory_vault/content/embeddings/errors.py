"""Embedding error hierarchy with machine-readable codes."""

from typing import Any


class EmbeddingError(Exception):
    """Base embedding error carrying a machine-readable ``code``."""

    code: str = "EMBEDDING_ERROR"

    def __init__(self, message: str | None = None, *, code: str | None = None) -> None:
        if code is not None:
            self.code = code
        self.message = message
        super().__init__(self.code, message)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}" if self.message else self.code

    def __reduce__(self) -> tuple[Any, ...]:
        return (_restore_error, (type(self), dict(self.__dict__)))


def _restore_error(cls: type[EmbeddingError], state: dict[str, Any]) -> EmbeddingError:
    error = cls.__new__(cls)
    error.args = (state.get("code"), state.get("message"))
    error.__dict__.update(state)
    return error


class RetryableEmbeddingError(EmbeddingError):
    """Transient embedding failure; may be retried."""


class TerminalEmbeddingError(EmbeddingError):
    """Permanent embedding failure; must never be retried."""


class EmbeddingRateLimitError(RetryableEmbeddingError):
    code = "EMBEDDING_RATE_LIMITED"

    def __init__(
        self,
        message: str | None = None,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class EmbeddingTimeoutError(RetryableEmbeddingError):
    code = "EMBEDDING_TIMEOUT"


class EmbeddingUnavailableError(RetryableEmbeddingError):
    code = "EMBEDDING_PROVIDER_UNAVAILABLE"


class EmbeddingIncompleteSetError(RetryableEmbeddingError):
    code = "EMBEDDING_INCOMPLETE_SET"


class EmbeddingProviderRejectedError(TerminalEmbeddingError):
    code = "EMBEDDING_PROVIDER_REJECTED"


class EmbeddingInvalidResponseError(TerminalEmbeddingError):
    code = "EMBEDDING_INVALID_RESPONSE"


class EmbeddingOutputValidationError(TerminalEmbeddingError):
    code = "EMBEDDING_OUTPUT_INVALID"


class EmbeddingInputTooLongError(TerminalEmbeddingError):
    code = "EMBEDDING_INPUT_TOO_LONG"


class EmbeddingConfigurationError(EmbeddingError):
    code = "EMBEDDING_CONFIGURATION_ERROR"
