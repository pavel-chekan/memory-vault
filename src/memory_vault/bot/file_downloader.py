"""aiogram-backed implementation of ``TelegramFileDownloader``.

All aiogram/aiohttp exception mapping lives here; workers see only the
download contract and the Telegram file error taxonomy. Error messages never
include request URLs or tokens.
"""

from typing import BinaryIO, NoReturn

import aiohttp
from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)

from memory_vault.services.telegram_download import (
    TelegramFileDownloader,
    TelegramFilePermanentError,
    TelegramFileTransientError,
)

TOO_LARGE_MARKER = "file is too big"
DEFAULT_DOWNLOAD_TIMEOUT_SECONDS = 60


def _bad_request(exc: TelegramBadRequest) -> NoReturn:
    message = str(exc)
    if TOO_LARGE_MARKER in message.lower():
        raise TelegramFilePermanentError("TELEGRAM_FILE_TOO_LARGE", message) from exc
    raise TelegramFilePermanentError("TELEGRAM_FILE_UNAVAILABLE", message) from exc


def _transient(exc: BaseException) -> TelegramFileTransientError:
    return TelegramFileTransientError(
        "TELEGRAM_DOWNLOAD_FAILED",
        f"telegram download failed ({type(exc).__name__})",
    )


def _unavailable(exc: BaseException) -> TelegramFilePermanentError:
    if isinstance(exc, aiohttp.ClientResponseError):
        detail = f"http {exc.status}"
    else:
        detail = type(exc).__name__
    return TelegramFilePermanentError(
        "TELEGRAM_FILE_UNAVAILABLE",
        f"telegram file unavailable ({detail})",
    )


def _raise_aiohttp_response(exc: aiohttp.ClientResponseError) -> NoReturn:
    """Classify an aiohttp HTTP response error.

    408/425/429 and 5xx are retryable; other 4xx (including expired/invalid
    ``file_path`` 400/403/404/410) are permanent unavailability. Non-HTTP
    statuses are treated as transient.
    """
    status = exc.status
    if status in {408, 425, 429} or status >= 500:
        raise _transient(exc) from exc
    if 400 <= status < 500:
        raise _unavailable(exc) from exc
    raise _transient(exc) from exc


class AiogramFileDownloader(TelegramFileDownloader):
    """Download Telegram files through an aiogram ``Bot``."""

    def __init__(
        self,
        bot: Bot,
        *,
        timeout_seconds: int = DEFAULT_DOWNLOAD_TIMEOUT_SECONDS,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        self._bot = bot
        self._timeout_seconds = timeout_seconds

    async def download(self, file_id: str, destination: BinaryIO) -> None:
        try:
            file = await self._bot.get_file(file_id)
        except TelegramBadRequest as exc:
            _bad_request(exc)
        except (TelegramRetryAfter, TelegramServerError, TelegramNetworkError) as exc:
            raise _transient(exc) from exc
        except aiohttp.ClientResponseError as exc:
            _raise_aiohttp_response(exc)
        except aiohttp.ClientError as exc:
            raise _transient(exc) from exc
        except (TimeoutError, OSError) as exc:
            raise _transient(exc) from exc
        except TelegramAPIError as exc:
            raise _unavailable(exc) from exc

        file_path = file.file_path
        if not file_path:
            raise TelegramFilePermanentError(
                "TELEGRAM_FILE_UNAVAILABLE",
                "telegram returned no file_path",
            )

        try:
            await self._bot.download_file(
                file_path,
                destination,
                seek=False,
                timeout=self._timeout_seconds,
            )
        except TelegramBadRequest as exc:
            _bad_request(exc)
        except (TelegramRetryAfter, TelegramServerError, TelegramNetworkError) as exc:
            raise _transient(exc) from exc
        except aiohttp.ClientResponseError as exc:
            _raise_aiohttp_response(exc)
        except aiohttp.ClientError as exc:
            raise _transient(exc) from exc
        except (TimeoutError, OSError) as exc:
            raise _transient(exc) from exc
        except TelegramAPIError as exc:
            raise _unavailable(exc) from exc
