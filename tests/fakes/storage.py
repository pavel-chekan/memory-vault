"""In-memory ``ObjectStorage`` fake for tests.

Not named ``test_*`` on purpose: pytest must not collect it. It implements the
``ObjectStorage`` protocol with deterministic chunking, call recording and
one-shot injectable failures.
"""

import hashlib
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from types import TracebackType
from typing import BinaryIO, Self

from memory_vault.storage.errors import StorageObjectNotFound
from memory_vault.storage.protocol import (
    DEFAULT_CHUNK_SIZE,
    ObjectMetadata,
    ObjectReader,
)


@dataclass(frozen=True, slots=True)
class FakeObject:
    data: bytes
    content_type: str | None = None
    etag: str | None = None


class AsyncChunkIterator:
    """Async iterator yielding deterministic chunks from a fake reader."""

    def __init__(self, reader: _FakeObjectReader, chunk_size: int) -> None:
        self._reader = reader
        self._chunk_size = chunk_size
        self._offset = 0

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> bytes:
        data = self._reader._data
        if data is None:
            raise RuntimeError("object stream is not open")
        if self._offset >= len(data):
            raise StopAsyncIteration
        end = self._offset + self._chunk_size
        chunk = data[self._offset : end]
        self._offset = end
        return chunk


class _FakeObjectReader:
    def __init__(self, storage: FakeObjectStorage, key: str, chunk_size: int) -> None:
        self._storage = storage
        self._key = key
        self._chunk_size = chunk_size
        self._data: bytes | None = None

    async def __aenter__(self) -> Self:
        self._storage._maybe_fail("open_stream")
        obj = self._storage.objects.get(self._key)
        if obj is None:
            raise StorageObjectNotFound(f"missing key {self._key!r}")
        self._data = obj.data
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._data = None

    def iter_chunks(self, *, chunk_size: int | None = None) -> AsyncIterator[bytes]:
        size = chunk_size if chunk_size is not None else self._chunk_size
        if size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        self._storage._maybe_fail("iter_chunks")
        return AsyncChunkIterator(self, size)


class AsyncKeyIterator:
    """Async iterator over matching keys recorded at call time."""

    def __init__(self, storage: FakeObjectStorage, keys: list[str]) -> None:
        self._storage = storage
        self._keys = keys
        self._index = 0

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> str:
        if self._index >= len(self._keys):
            raise StopAsyncIteration
        key = self._keys[self._index]
        self._index += 1
        return key


class FakeObjectStorage:
    """In-memory implementation of ``ObjectStorage`` for tests."""

    def __init__(
        self,
        *,
        presign_max_ttl: timedelta = timedelta(seconds=3600),
        default_chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.objects: dict[str, FakeObject] = {}
        self.presign_max_ttl = presign_max_ttl
        self.default_chunk_size = default_chunk_size

        self.calls: list[str] = []
        self.ensure_bucket_calls = 0
        self.put_calls: list[tuple[str, str | None, int]] = []
        self.open_calls: list[str] = []
        self.head_calls: list[str] = []
        self.delete_calls: list[str] = []
        self.iter_keys_calls: list[str] = []
        self.presign_calls: list[tuple[str, timedelta]] = []

        self._failures: dict[str, list[BaseException]] = {}

    def seed(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = "application/pdf",
    ) -> None:
        """Insert an object directly, as if a previous worker had uploaded it."""
        digest = hashlib.sha256(data).hexdigest()[:32]
        self.objects[key] = FakeObject(data=data, content_type=content_type, etag=digest)

    def inject_failure(self, operation: str, error: BaseException) -> None:
        """Make the next call to ``operation`` raise ``error`` once."""
        self._failures.setdefault(operation, []).append(error)

    def _maybe_fail(self, operation: str) -> None:
        errors = self._failures.get(operation)
        if errors:
            raise errors.pop(0)

    async def ensure_bucket(self) -> None:
        self.calls.append("ensure_bucket")
        self.ensure_bucket_calls += 1
        self._maybe_fail("ensure_bucket")

    async def put_stream(
        self,
        key: str,
        stream: BinaryIO,
        *,
        content_type: str,
        expected_size: int,
    ) -> ObjectMetadata:
        self.calls.append("put_stream")
        self.put_calls.append((key, content_type, expected_size))
        self._maybe_fail("put_stream")
        stream.seek(0)
        data = stream.read()
        if len(data) != expected_size:
            raise ValueError(
                f"expected_size {expected_size} does not match stream length {len(data)}"
            )
        digest = hashlib.sha256(data).hexdigest()[:32]
        self.objects[key] = FakeObject(data=data, content_type=content_type, etag=digest)
        return ObjectMetadata(key=key, size=len(data), content_type=content_type, etag=digest)

    def open_stream(self, key: str, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> ObjectReader:
        self.calls.append("open_stream")
        self.open_calls.append(key)
        return _FakeObjectReader(self, key, chunk_size)

    async def head(self, key: str) -> ObjectMetadata | None:
        self.calls.append("head")
        self.head_calls.append(key)
        self._maybe_fail("head")
        obj = self.objects.get(key)
        if obj is None:
            return None
        return ObjectMetadata(
            key=key,
            size=len(obj.data),
            content_type=obj.content_type,
            etag=obj.etag,
        )

    async def delete(self, key: str) -> None:
        self.calls.append("delete")
        self.delete_calls.append(key)
        self._maybe_fail("delete")
        self.objects.pop(key, None)

    def iter_keys(self, prefix: str) -> AsyncIterator[str]:
        self.calls.append("iter_keys")
        self.iter_keys_calls.append(prefix)
        self._maybe_fail("iter_keys")
        return AsyncKeyIterator(self, [k for k in sorted(self.objects) if k.startswith(prefix)])

    async def presign_get(self, key: str, *, expires_in: timedelta) -> str:
        self.calls.append("presign_get")
        self.presign_calls.append((key, expires_in))
        self._maybe_fail("presign_get")
        total_seconds = expires_in.total_seconds()
        if not (0 < total_seconds <= self.presign_max_ttl.total_seconds()):
            raise ValueError(
                f"expires_in must be greater than zero and at most "
                f"{self.presign_max_ttl.total_seconds()} seconds"
            )
        return f"https://fake-storage.invalid/{key}?expires={int(total_seconds)}"
