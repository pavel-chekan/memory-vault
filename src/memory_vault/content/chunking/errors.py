"""Chunking error hierarchy with machine-readable codes."""


class ChunkingError(Exception):
    """Base chunking error carrying a machine-readable ``code``.

    ``args`` keeps both values for picklability.
    """

    def __init__(self, code: str, message: str | None = None) -> None:
        super().__init__(code, message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"{self.code}: {self.message}" if self.message else self.code


class TerminalChunkingError(ChunkingError):
    """Permanent chunking failure; must never be retried."""


class RetryableChunkingError(ChunkingError):
    """Transient chunking failure; a caller may retry."""
