"""Fake Telegram file downloader for tests (not collected by pytest)."""

import inspect
from collections.abc import Awaitable, Callable
from typing import BinaryIO


class FakeTelegramFileDownloader:
    def __init__(
        self,
        *,
        payload: bytes = b"",
        payloads: dict[str, bytes] | None = None,
        error: BaseException | None = None,
        on_download: Callable[[str, BinaryIO], Awaitable[None] | None] | None = None,
        chunk_size: int | None = None,
    ) -> None:
        self.payload = payload
        self.payloads = dict(payloads or {})
        self.error = error
        self.on_download = on_download
        self.chunk_size = chunk_size
        self.file_ids: list[str] = []

    async def download(self, file_id: str, destination: BinaryIO) -> None:
        self.file_ids.append(file_id)
        if self.on_download is not None:
            result = self.on_download(file_id, destination)
            if inspect.isawaitable(result):
                await result
        if self.error is not None:
            raise self.error
        data = self.payloads.get(file_id, self.payload)
        if self.chunk_size is None:
            destination.write(data)
        else:
            for offset in range(0, len(data), self.chunk_size):
                destination.write(data[offset : offset + self.chunk_size])
        destination.flush()
