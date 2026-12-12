"""Extraction error hierarchy with machine-readable codes.

Every extraction failure is an ``ExtractionError`` carrying a ``code`` and an
optional ``message``. ``args`` stays populated with both values so exceptions
are picklable (workers serialize failures across process boundaries).

``RetryableExtractionError`` vs ``TerminalExtractionError`` distinction:

- ``RetryableExtractionError`` signals transient failures a caller may retry.
- ``TerminalExtractionError`` signals permanent failures that must never be
  retried — corrupted, encrypted and oversized PDFs fall in this category,
  because re-attempting cannot change the source bytes.
"""


class ExtractionError(Exception):
    """Base extraction error; carries a machine-readable ``code``.

    ``__str__`` renders ``"<code>: <message>"`` when a message is present,
    and the bare code otherwise. ``args`` keeps both values for picklability.
    """

    def __init__(self, code: str, message: str | None = None) -> None:
        super().__init__(code, message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"{self.code}: {self.message}" if self.message else self.code


class RetryableExtractionError(ExtractionError):
    """Transient extraction failure; a caller may choose to retry."""


class TerminalExtractionError(ExtractionError):
    """Permanent extraction failure; must never be retried."""
