"""Telegram file download contract and error taxonomy.

This module is deliberately free of ``aiogram`` imports so workers and tests
can depend on the contract without loading the bot framework.
"""

from typing import BinaryIO, Protocol, runtime_checkable


class TelegramFileError(Exception):
    """Base Telegram file error carrying a machine-readable ``code``."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        self.message = message
        super().__init__(code, message)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}" if self.message else self.code


class TelegramFilePermanentError(TelegramFileError):
    """Non-retryable Telegram file failure (too large, unavailable)."""


class TelegramFileTransientError(TelegramFileError):
    """Retryable Telegram download failure (network, 429, 5xx, timeout)."""


@runtime_checkable
class TelegramFileDownloader(Protocol):
    async def download(self, file_id: str, destination: BinaryIO) -> None: ...
