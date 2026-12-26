"""Dependency-free object storage contracts.

This module must never import ``aiobotocore`` or ``botocore`` so callers and
tests can use the contracts without loading a concrete client library.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from types import TracebackType
from typing import BinaryIO, Protocol, Self, runtime_checkable

DEFAULT_CHUNK_SIZE = 64 * 1024


@dataclass(frozen=True, slots=True)
class ObjectMetadata:
    key: str
    size: int
    content_type: str | None
    etag: str | None


@runtime_checkable
class ObjectReader(Protocol):
    """An open object stream; use as an async context manager."""

    async def __aenter__(self) -> Self: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...

    def iter_chunks(self, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> AsyncIterator[bytes]: ...


@runtime_checkable
class ObjectStorage(Protocol):
    """Minimal private object storage contract."""

    async def ensure_bucket(self) -> None: ...

    async def put_stream(
        self,
        key: str,
        stream: BinaryIO,
        *,
        content_type: str,
        expected_size: int,
    ) -> ObjectMetadata: ...

    def open_stream(self, key: str, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> ObjectReader: ...

    async def head(self, key: str) -> ObjectMetadata | None: ...

    async def delete(self, key: str) -> None: ...

    def iter_keys(self, prefix: str) -> AsyncIterator[str]: ...

    async def presign_get(self, key: str, *, expires_in: timedelta) -> str: ...
