"""S3-compatible private object storage adapter.

All ``aiobotocore``/``botocore`` types are confined to this module. One client
is created per application lifespan by :func:`create_object_storage`; callers
observe only the :class:`ObjectStorage` protocol and the storage error
taxonomy from :mod:`memory_vault.storage.errors`.

Bucket contents are private: no ACLs or bucket policies are set, and presigned
GET URLs are produced only by :meth:`S3ObjectStorage.presign_get` and never
logged.
"""

import logging
import math
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from types import TracebackType
from typing import Any, BinaryIO, Self

from aiobotocore.config import AioConfig
from aiobotocore.session import AioSession
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    HTTPClientError,
    IncompleteReadError,
    ReadTimeoutError,
    ResponseStreamingError,
    SSLError,
)
from botocore.exceptions import (
    ConnectionError as BotocoreConnectionError,
)

from memory_vault.config import Settings
from memory_vault.storage.errors import (
    StorageConfigurationError,
    StorageError,
    StorageObjectNotFound,
    StoragePermanentError,
    StorageTransientError,
)
from memory_vault.storage.protocol import (
    DEFAULT_CHUNK_SIZE,
    ObjectMetadata,
    ObjectReader,
    ObjectStorage,
)

logger = logging.getLogger(__name__)

_OBJECT_NOT_FOUND_CODES = frozenset({"NoSuchKey", "NotFound"})
_NO_SUCH_BUCKET_CODE = "NoSuchBucket"
_TRANSIENT_CODES = frozenset(
    {
        "SlowDown",
        "RequestTimeout",
        "Throttling",
        "ThrottlingException",
        "InternalError",
        "ServiceUnavailable",
    }
)


def _response_code(exc: ClientError) -> str:
    error = exc.response.get("Error")
    if isinstance(error, dict):
        code = error.get("Code")
        if isinstance(code, str):
            return code
    return ""


def _response_status(exc: ClientError) -> int | None:
    metadata = exc.response.get("ResponseMetadata")
    if isinstance(metadata, dict):
        status = metadata.get("HTTPStatusCode")
        if isinstance(status, int):
            return status
    return None


def _is_no_such_bucket(exc: ClientError) -> bool:
    return _response_code(exc) == _NO_SUCH_BUCKET_CODE


def _is_object_not_found(exc: ClientError) -> bool:
    """True only for a missing object (never for a missing bucket).

    S3 reports a missing bucket as ``NoSuchBucket`` (often with HTTP 404), and
    a missing object as ``NoSuchKey`` or a bare 404. A missing bucket is a
    configuration problem, not a missing object, so it is excluded here and
    mapped to ``StorageConfigurationError`` separately.
    """
    if _is_no_such_bucket(exc):
        return False
    if _response_code(exc) in _OBJECT_NOT_FOUND_CODES:
        return True
    return _response_status(exc) == 404


def _is_bucket_missing(exc: ClientError) -> bool:
    """``head_bucket`` reports a missing bucket as 404 / ``NoSuchBucket``."""
    return _is_no_such_bucket(exc) or _response_status(exc) == 404


def _is_transient_client_error(exc: ClientError) -> bool:
    status = _response_status(exc)
    if status == 429 or (status is not None and status >= 500):
        return True
    return _response_code(exc) in _TRANSIENT_CODES


def _client_error_message(operation: str, key: str | None, exc: ClientError) -> str:
    code = _response_code(exc) or "UnknownError"
    status = _response_status(exc)
    target = f" for key {key!r}" if key is not None else ""
    status_part = f" (HTTP {status})" if status is not None else ""
    return f"{operation} failed{target}: {code}{status_part}"


def _map_client_error(
    exc: ClientError,
    *,
    operation: str,
    key: str | None = None,
) -> StorageError:
    """Map a botocore ``ClientError`` onto the storage taxonomy.

    Bucket existence errors (``NoSuchBucket``) are configuration errors on every
    operation. Object existence errors (``NoSuchKey`` or a 404 without
    ``NoSuchBucket``) are ``StorageObjectNotFound``. Object-level 403 /
    ``AccessDenied`` stays ``StoragePermanentError``: retrying cannot fix a
    credentials/policy problem, and callers treat it as terminal.
    """
    message = _client_error_message(operation, key, exc)
    if _is_no_such_bucket(exc):
        return StorageConfigurationError(message)
    if _is_object_not_found(exc):
        return StorageObjectNotFound(message)
    if _is_transient_client_error(exc):
        return StorageTransientError(message)
    return StoragePermanentError(message)


def _map_botocore_error(
    exc: BotoCoreError,
    *,
    operation: str,
    key: str | None = None,
) -> StorageError:
    target = f" for key {key!r}" if key is not None else ""
    message = f"{operation} failed{target}: {type(exc).__name__}"
    if isinstance(
        exc,
        (
            ConnectTimeoutError,
            ReadTimeoutError,
            EndpointConnectionError,
            BotocoreConnectionError,
            SSLError,
            HTTPClientError,
            IncompleteReadError,
            ResponseStreamingError,
        ),
    ):
        return StorageTransientError(message)
    return StoragePermanentError(message)


def _normalize_etag(etag: object) -> str | None:
    if not isinstance(etag, str):
        return None
    return etag.strip('"') or None


class _S3ObjectReader:
    """Async context manager wrapping a streaming S3 ``get_object`` body."""

    def __init__(self, client: Any, bucket: str, key: str, chunk_size: int) -> None:
        self._client = client
        self._bucket = bucket
        self._key = key
        self._chunk_size = chunk_size
        self._body: Any | None = None

    async def __aenter__(self) -> Self:
        try:
            response = await self._client.get_object(Bucket=self._bucket, Key=self._key)
        except ClientError as exc:
            raise _map_client_error(
                exc,
                operation="get_object",
                key=self._key,
            ) from exc
        except BotoCoreError as exc:
            raise _map_botocore_error(exc, operation="get_object", key=self._key) from exc
        except TimeoutError as exc:
            raise StorageTransientError(f"get_object timed out for key {self._key!r}") from exc
        except OSError as exc:
            raise StorageTransientError(
                f"get_object failed for key {self._key!r}: {type(exc).__name__}"
            ) from exc

        self._body = response["Body"]
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        body = self._body
        self._body = None
        if body is None:
            return

        try:
            await body.aclose()
        except ClientError as close_exc:
            mapped = _map_client_error(
                close_exc,
                operation="close_object",
                key=self._key,
            )
            if exc is not None:
                logger.warning(
                    "Ignoring close_object error for key %s while propagating body error: %s",
                    self._key,
                    mapped,
                )
                return
            raise mapped from close_exc
        except BotoCoreError as close_exc:
            mapped = _map_botocore_error(
                close_exc,
                operation="close_object",
                key=self._key,
            )
            if exc is not None:
                logger.warning(
                    "Ignoring close_object error for key %s while propagating body error: %s",
                    self._key,
                    mapped,
                )
                return
            raise mapped from close_exc
        except TimeoutError as close_exc:
            if exc is not None:
                logger.warning(
                    "Ignoring close_object timeout for key %s while propagating body error",
                    self._key,
                )
                return
            raise StorageTransientError(
                f"close_object timed out for key {self._key!r}"
            ) from close_exc
        except OSError as close_exc:
            if exc is not None:
                logger.warning(
                    "Ignoring close_object error for key %s while propagating body error: %s",
                    self._key,
                    type(close_exc).__name__,
                )
                return
            raise StorageTransientError(
                f"close_object failed for key {self._key!r}: {type(close_exc).__name__}"
            ) from close_exc

    async def iter_chunks(self, *, chunk_size: int | None = None) -> AsyncIterator[bytes]:
        body = self._body
        if body is None:
            raise RuntimeError("object stream is not open")

        size = chunk_size if chunk_size is not None else self._chunk_size
        try:
            async for chunk in body.iter_chunks(size):
                yield chunk
        except ClientError as exc:
            raise _map_client_error(exc, operation="read_object", key=self._key) from exc
        except BotoCoreError as exc:
            raise _map_botocore_error(exc, operation="read_object", key=self._key) from exc
        except TimeoutError as exc:
            raise StorageTransientError(f"read_object timed out for key {self._key!r}") from exc
        except OSError as exc:
            raise StorageTransientError(
                f"read_object failed for key {self._key!r}: {type(exc).__name__}"
            ) from exc


class S3ObjectStorage:
    """Private S3-compatible object storage backed by one aiobotocore client."""

    def __init__(
        self,
        client: Any,
        *,
        bucket: str,
        region: str,
        presign_ttl_seconds: int,
    ) -> None:
        self._client = client
        self._bucket = bucket
        self._region = region
        self._presign_ttl_seconds = presign_ttl_seconds

    async def ensure_bucket(self) -> None:
        try:
            await self._client.head_bucket(Bucket=self._bucket)
            return
        except ClientError as exc:
            if _is_bucket_missing(exc):
                pass
            else:
                status = _response_status(exc)
                code = _response_code(exc)
                if code == "BucketAlreadyExists" or status == 403:
                    raise StorageConfigurationError(
                        f"cannot access bucket {self._bucket!r}: "
                        f"{code or 'Forbidden'} (HTTP {status})"
                    ) from exc
                if _is_transient_client_error(exc):
                    raise StorageTransientError(
                        f"head_bucket failed for bucket {self._bucket!r}: {code or 'UnknownError'}"
                    ) from exc
                raise StoragePermanentError(
                    f"head_bucket failed for bucket {self._bucket!r}: {code or 'UnknownError'}"
                ) from exc
        except BotoCoreError as exc:
            raise _map_botocore_error(exc, operation="head_bucket") from exc
        except TimeoutError as exc:
            raise StorageTransientError(
                f"head_bucket timed out for bucket {self._bucket!r}"
            ) from exc

        kwargs: dict[str, Any] = {"Bucket": self._bucket}
        if self._region != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": self._region}

        try:
            await self._client.create_bucket(**kwargs)
        except ClientError as exc:
            code = _response_code(exc)
            status = _response_status(exc)
            if code == "BucketAlreadyOwnedByYou":
                return
            if code == "BucketAlreadyExists" or status == 403:
                raise StorageConfigurationError(
                    f"cannot create bucket {self._bucket!r}: {code or 'Forbidden'}"
                ) from exc
            if _is_transient_client_error(exc):
                raise StorageTransientError(
                    f"create_bucket failed for bucket {self._bucket!r}: {code or 'UnknownError'}"
                ) from exc
            raise StoragePermanentError(
                f"create_bucket failed for bucket {self._bucket!r}: {code or 'UnknownError'}"
            ) from exc
        except BotoCoreError as exc:
            raise _map_botocore_error(exc, operation="create_bucket") from exc
        except TimeoutError as exc:
            raise StorageTransientError(
                f"create_bucket timed out for bucket {self._bucket!r}"
            ) from exc

    async def put_stream(
        self,
        key: str,
        stream: BinaryIO,
        *,
        content_type: str,
        expected_size: int,
    ) -> ObjectMetadata:
        """Upload ``stream`` as one ``put_object`` without any ACL.

        ``ContentLength`` is sent as ``expected_size`` and botocore/HTTP enforce
        that body length; callers are responsible for giving a stream whose
        length matches (the source-file worker verifies the temp file size
        before calling). The stream is rewound inside the mapped ``try`` so a
        local seek failure is translated instead of escaping raw.
        """
        try:
            stream.seek(0)
            response = await self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=stream,
                ContentLength=expected_size,
                ContentType=content_type,
            )
        except ClientError as exc:
            raise _map_client_error(exc, operation="put_object", key=key) from exc
        except BotoCoreError as exc:
            raise _map_botocore_error(exc, operation="put_object", key=key) from exc
        except TimeoutError as exc:
            raise StorageTransientError(f"put_object timed out for key {key!r}") from exc
        except OSError as exc:
            raise StoragePermanentError(
                f"put_object failed for key {key!r}: local stream error {type(exc).__name__}"
            ) from exc

        return ObjectMetadata(
            key=key,
            size=expected_size,
            content_type=content_type,
            etag=_normalize_etag(response.get("ETag")),
        )

    def open_stream(self, key: str, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> ObjectReader:
        return _S3ObjectReader(self._client, self._bucket, key, chunk_size)

    async def head(self, key: str) -> ObjectMetadata | None:
        try:
            response = await self._client.head_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            if _is_object_not_found(exc):
                return None
            raise _map_client_error(exc, operation="head_object", key=key) from exc
        except BotoCoreError as exc:
            raise _map_botocore_error(exc, operation="head_object", key=key) from exc
        except TimeoutError as exc:
            raise StorageTransientError(f"head_object timed out for key {key!r}") from exc

        length = response.get("ContentLength")
        content_type = response.get("ContentType")
        return ObjectMetadata(
            key=key,
            size=length if isinstance(length, int) else 0,
            content_type=content_type if isinstance(content_type, str) else None,
            etag=_normalize_etag(response.get("ETag")),
        )

    async def delete(self, key: str) -> None:
        try:
            await self._client.delete_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            if _is_object_not_found(exc):
                return
            raise _map_client_error(exc, operation="delete_object", key=key) from exc
        except BotoCoreError as exc:
            raise _map_botocore_error(exc, operation="delete_object", key=key) from exc
        except TimeoutError as exc:
            raise StorageTransientError(f"delete_object timed out for key {key!r}") from exc

    async def iter_keys(self, prefix: str) -> AsyncIterator[str]:
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self._bucket, "Prefix": prefix}
            if token is not None:
                kwargs["ContinuationToken"] = token
            try:
                response = await self._client.list_objects_v2(**kwargs)
            except ClientError as exc:
                raise _map_client_error(exc, operation="list_objects_v2") from exc
            except BotoCoreError as exc:
                raise _map_botocore_error(exc, operation="list_objects_v2") from exc
            except TimeoutError as exc:
                raise StorageTransientError("list_objects_v2 timed out") from exc

            contents = response.get("Contents")
            if isinstance(contents, list):
                for entry in contents:
                    if isinstance(entry, dict):
                        key = entry.get("Key")
                        if isinstance(key, str):
                            yield key

            if not response.get("IsTruncated"):
                return
            next_token = response.get("NextContinuationToken")
            if not isinstance(next_token, str) or not next_token:
                return
            token = next_token

    async def presign_get(self, key: str, *, expires_in: timedelta) -> str:
        total_seconds = expires_in.total_seconds()
        if not (0 < total_seconds <= self._presign_ttl_seconds):
            raise ValueError(
                f"expires_in must be greater than zero and at most "
                f"{self._presign_ttl_seconds} seconds"
            )
        ttl_seconds = max(1, math.ceil(total_seconds))
        try:
            url = await self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self._bucket, "Key": key},
                ExpiresIn=ttl_seconds,
            )
        except ClientError as exc:
            raise _map_client_error(exc, operation="generate_presigned_url", key=key) from exc
        except BotoCoreError as exc:
            raise _map_botocore_error(exc, operation="generate_presigned_url", key=key) from exc

        logger.debug("Generated presigned GET URL for key %s", key)
        return str(url)


@asynccontextmanager
async def _object_storage_context(settings: Settings) -> AsyncIterator[ObjectStorage]:
    session = AioSession()
    config = AioConfig(
        s3={
            "addressing_style": "path" if settings.storage_use_path_style else "virtual",
        },
        signature_version="s3v4",
        retries={
            "max_attempts": settings.storage_max_attempts,
            "mode": "standard",
        },
        connect_timeout=settings.storage_connect_timeout_seconds,
        read_timeout=settings.storage_read_timeout_seconds,
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    )

    async with session.create_client(
        "s3",
        endpoint_url=settings.storage_endpoint_url,
        region_name=settings.storage_region,
        aws_access_key_id=settings.storage_access_key.get_secret_value(),
        aws_secret_access_key=settings.storage_secret_key.get_secret_value(),
        config=config,
    ) as client:
        yield S3ObjectStorage(
            client,
            bucket=settings.storage_bucket,
            region=settings.storage_region,
            presign_ttl_seconds=settings.storage_presign_ttl_seconds,
        )


def create_object_storage(settings: Settings) -> AbstractAsyncContextManager[ObjectStorage]:
    """Open a lifespan-scoped S3 storage client."""
    return _object_storage_context(settings)
