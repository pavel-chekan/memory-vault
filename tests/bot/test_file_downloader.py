from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest
from aiogram.exceptions import (
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.methods import GetFile
from aiohttp.client_reqrep import RequestInfo
from multidict import CIMultiDict
from yarl import URL

from memory_vault.bot.file_downloader import AiogramFileDownloader
from memory_vault.services.telegram_download import (
    TelegramFilePermanentError,
    TelegramFileTransientError,
)

_METHOD = GetFile(file_id="file-id")


class _FakeBot:
    def __init__(
        self,
        *,
        file: Any = None,
        get_file_error: BaseException | None = None,
        download_error: BaseException | None = None,
        data: bytes = b"payload",
    ) -> None:
        self.file = file
        self.get_file_error = get_file_error
        self.download_error = download_error
        self.data = data
        self.get_file_calls: list[str] = []
        self.download_calls: list[tuple[str, Any, bool, int]] = []

    async def get_file(self, file_id: str) -> Any:
        self.get_file_calls.append(file_id)
        if self.get_file_error is not None:
            raise self.get_file_error
        return self.file

    async def download_file(
        self,
        file_path: str,
        destination: Any,
        seek: bool = True,
        **kwargs: Any,
    ) -> None:
        self.download_calls.append((file_path, destination, seek, kwargs.get("timeout", 30)))
        if self.download_error is not None:
            raise self.download_error
        destination.write(self.data)
        destination.flush()


async def test_download_get_file_then_downloads_without_seek() -> None:
    bot = _FakeBot(file=SimpleNamespace(file_path="documents/file.pdf"))
    destination = SimpleNamespace(chunks=[])

    class _Sink:
        def write(self, chunk: bytes) -> None:
            destination.chunks.append(chunk)

        def flush(self) -> None:
            pass

    sink = _Sink()
    downloader = AiogramFileDownloader(bot)  # type: ignore[arg-type]

    await downloader.download("file-id", sink)  # type: ignore[arg-type]

    assert bot.get_file_calls == ["file-id"]
    assert len(bot.download_calls) == 1
    path, passed_sink, seek, timeout = bot.download_calls[0]
    assert path == "documents/file.pdf"
    assert passed_sink is sink
    assert seek is False
    assert timeout == 60


@pytest.mark.parametrize(
    ("error", "expected_type", "expected_code"),
    [
        (
            TelegramBadRequest(_METHOD, "Bad Request: file is too big"),
            TelegramFilePermanentError,
            "TELEGRAM_FILE_TOO_LARGE",
        ),
        (
            TelegramBadRequest(_METHOD, "Bad Request: invalid file_id"),
            TelegramFilePermanentError,
            "TELEGRAM_FILE_UNAVAILABLE",
        ),
        (
            TelegramForbiddenError(_METHOD, "Forbidden: bot was blocked by the user"),
            TelegramFilePermanentError,
            "TELEGRAM_FILE_UNAVAILABLE",
        ),
        (
            TelegramRetryAfter(_METHOD, "Too Many Requests", retry_after=5),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
        (
            TelegramServerError(_METHOD, "Internal Server Error"),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
        (
            TelegramNetworkError(_METHOD, "Connection reset"),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
        (
            TimeoutError("timed out"),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
        (
            OSError("connection lost"),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
    ],
)
async def test_get_file_error_mapping(
    error: BaseException,
    expected_type: type[Exception],
    expected_code: str,
) -> None:
    bot = _FakeBot(get_file_error=error)
    downloader = AiogramFileDownloader(bot)  # type: ignore[arg-type]

    with pytest.raises(expected_type) as exc_info:
        await downloader.download("file-id", SimpleNamespace())  # type: ignore[arg-type]

    assert exc_info.value.code == expected_code
    assert bot.download_calls == []


async def test_missing_file_path_is_permanent_unavailable() -> None:
    bot = _FakeBot(file=SimpleNamespace(file_path=None))
    downloader = AiogramFileDownloader(bot)  # type: ignore[arg-type]

    with pytest.raises(TelegramFilePermanentError) as exc_info:
        await downloader.download("file-id", SimpleNamespace())  # type: ignore[arg-type]

    assert exc_info.value.code == "TELEGRAM_FILE_UNAVAILABLE"
    assert bot.download_calls == []


@pytest.mark.parametrize(
    ("error", "expected_type", "expected_code"),
    [
        (
            TelegramBadRequest(_METHOD, "Bad Request: file is too big"),
            TelegramFilePermanentError,
            "TELEGRAM_FILE_TOO_LARGE",
        ),
        (
            TelegramBadRequest(_METHOD, "Bad Request: wrong file_id"),
            TelegramFilePermanentError,
            "TELEGRAM_FILE_UNAVAILABLE",
        ),
        (
            TelegramRetryAfter(_METHOD, "Too Many Requests", retry_after=3),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
        (
            TelegramServerError(_METHOD, "Bad Gateway"),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
        (
            TelegramNetworkError(_METHOD, "Disconnected"),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
        (
            TimeoutError(),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
        (
            OSError("reset"),
            TelegramFileTransientError,
            "TELEGRAM_DOWNLOAD_FAILED",
        ),
    ],
)
async def test_download_error_mapping(
    error: BaseException,
    expected_type: type[Exception],
    expected_code: str,
) -> None:
    bot = _FakeBot(
        file=SimpleNamespace(file_path="documents/file.pdf"),
        download_error=error,
    )
    downloader = AiogramFileDownloader(bot)  # type: ignore[arg-type]

    with pytest.raises(expected_type) as exc_info:
        await downloader.download("file-id", SimpleNamespace())  # type: ignore[arg-type]

    assert exc_info.value.code == expected_code


async def test_transient_error_message_does_not_leak_network_details() -> None:
    bot = _FakeBot(
        get_file_error=TelegramNetworkError(
            _METHOD,
            "https://api.telegram.org/bot12345:secret/getFile failed",
        )
    )
    downloader = AiogramFileDownloader(bot)  # type: ignore[arg-type]

    with pytest.raises(TelegramFileTransientError) as exc_info:
        await downloader.download("file-id", SimpleNamespace())  # type: ignore[arg-type]

    assert "secret" not in str(exc_info.value)
    assert "12345" not in str(exc_info.value)


def _request_info() -> RequestInfo:
    return RequestInfo(
        URL("https://api.telegram.org/file/bot-token/documents/file.pdf"),
        "GET",
        CIMultiDict(),
    )


def _response_error(status: int) -> aiohttp.ClientResponseError:
    return aiohttp.ClientResponseError(
        _request_info(),
        (),
        status=status,
        message=f"http {status}",
    )


@pytest.mark.parametrize(
    ("status", "expected_type", "expected_code"),
    [
        (408, TelegramFileTransientError, "TELEGRAM_DOWNLOAD_FAILED"),
        (425, TelegramFileTransientError, "TELEGRAM_DOWNLOAD_FAILED"),
        (429, TelegramFileTransientError, "TELEGRAM_DOWNLOAD_FAILED"),
        (500, TelegramFileTransientError, "TELEGRAM_DOWNLOAD_FAILED"),
        (503, TelegramFileTransientError, "TELEGRAM_DOWNLOAD_FAILED"),
        (400, TelegramFilePermanentError, "TELEGRAM_FILE_UNAVAILABLE"),
        (403, TelegramFilePermanentError, "TELEGRAM_FILE_UNAVAILABLE"),
        (404, TelegramFilePermanentError, "TELEGRAM_FILE_UNAVAILABLE"),
        (410, TelegramFilePermanentError, "TELEGRAM_FILE_UNAVAILABLE"),
    ],
)
async def test_aiohttp_response_errors_map_by_status(
    status: int,
    expected_type: type[Exception],
    expected_code: str,
) -> None:
    for phase in ("get_file", "download_file"):
        bot = _FakeBot(
            file=SimpleNamespace(file_path="documents/file.pdf"),
            get_file_error=_response_error(status) if phase == "get_file" else None,
            download_error=_response_error(status) if phase == "download_file" else None,
        )
        downloader = AiogramFileDownloader(bot)  # type: ignore[arg-type]

        with pytest.raises(expected_type) as exc_info:
            await downloader.download("file-id", SimpleNamespace())  # type: ignore[arg-type]

        assert exc_info.value.code == expected_code
        if expected_type is TelegramFilePermanentError:
            assert not isinstance(exc_info.value, TelegramFileTransientError)
        if phase == "get_file":
            assert bot.download_calls == []


@pytest.mark.parametrize(
    "error",
    [
        aiohttp.ClientPayloadError("payload broken"),
        aiohttp.ClientConnectionError("connection reset"),
        aiohttp.ServerDisconnectedError("disconnected"),
    ],
)
async def test_aiohttp_client_errors_are_transient(
    error: BaseException,
) -> None:
    for phase in ("get_file", "download_file"):
        bot = _FakeBot(
            file=SimpleNamespace(file_path="documents/file.pdf"),
            get_file_error=error if phase == "get_file" else None,
            download_error=error if phase == "download_file" else None,
        )
        downloader = AiogramFileDownloader(bot)  # type: ignore[arg-type]

        with pytest.raises(TelegramFileTransientError) as exc_info:
            await downloader.download("file-id", SimpleNamespace())  # type: ignore[arg-type]

        assert exc_info.value.code == "TELEGRAM_DOWNLOAD_FAILED"


async def test_custom_timeout_is_passed_to_download_file() -> None:
    bot = _FakeBot(file=SimpleNamespace(file_path="documents/file.pdf"))
    downloader = AiogramFileDownloader(bot, timeout_seconds=45)  # type: ignore[arg-type]

    class _Sink:
        def write(self, chunk: bytes) -> None:
            pass

        def flush(self) -> None:
            pass

    await downloader.download("file-id", _Sink())  # type: ignore[arg-type]

    assert bot.download_calls[0][3] == 45


@pytest.mark.parametrize("value", [0, -1])
def test_timeout_must_be_positive(value: int) -> None:
    with pytest.raises(ValueError):
        AiogramFileDownloader(_FakeBot(), timeout_seconds=value)  # type: ignore[arg-type]


async def test_destination_exception_propagates_unchanged() -> None:
    class _SinkAbort(Exception):
        pass

    class _AbortingSink:
        def write(self, chunk: bytes) -> None:
            raise _SinkAbort("bounded writer aborted")

        def flush(self) -> None:
            pass

    bot = _FakeBot(file=SimpleNamespace(file_path="documents/file.pdf"))
    downloader = AiogramFileDownloader(bot)  # type: ignore[arg-type]

    with pytest.raises(_SinkAbort, match="bounded writer aborted"):
        await downloader.download("file-id", _AbortingSink())  # type: ignore[arg-type]
