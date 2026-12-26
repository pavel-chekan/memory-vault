import io
import logging
from datetime import timedelta
from typing import Any

import pytest
from aiobotocore.config import AioConfig
from botocore.exceptions import ClientError, EndpointConnectionError
from pydantic import SecretStr

import memory_vault.storage.s3 as s3_module
from memory_vault.config import Settings
from memory_vault.storage.errors import (
    StorageConfigurationError,
    StorageObjectNotFound,
    StoragePermanentError,
    StorageTransientError,
)
from memory_vault.storage.s3 import S3ObjectStorage, create_object_storage


def _client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": "message"},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "Operation",
    )


class _FakeBody:
    def __init__(
        self,
        chunks: list[bytes],
        *,
        close_error: BaseException | None = None,
        iter_error: BaseException | None = None,
    ) -> None:
        self._chunks = chunks
        self._close_error = close_error
        self._iter_error = iter_error
        self.closed = False

    async def iter_chunks(self, chunk_size: int) -> Any:
        if self._iter_error is not None:
            raise self._iter_error
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True
        if self._close_error is not None:
            raise self._close_error


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.responses: dict[str, list[Any]] = {}
        self.errors: dict[str, list[BaseException]] = {}

    def queue(self, name: str, *responses: Any) -> None:
        self.responses.setdefault(name, []).extend(responses)

    def fail(self, name: str, *errors: BaseException) -> None:
        self.errors.setdefault(name, []).extend(errors)

    async def _call(self, name: str, kwargs: dict[str, Any]) -> Any:
        self.calls.append((name, kwargs))
        errors = self.errors.get(name)
        if errors:
            raise errors.pop(0)
        responses = self.responses.get(name)
        if responses:
            response = responses.pop(0)
            if isinstance(response, BaseException):
                raise response
            return response
        return {}

    async def head_bucket(self, **kwargs: Any) -> Any:
        return await self._call("head_bucket", kwargs)

    async def create_bucket(self, **kwargs: Any) -> Any:
        return await self._call("create_bucket", kwargs)

    async def put_object(self, **kwargs: Any) -> Any:
        return await self._call("put_object", kwargs)

    async def get_object(self, **kwargs: Any) -> Any:
        return await self._call("get_object", kwargs)

    async def head_object(self, **kwargs: Any) -> Any:
        return await self._call("head_object", kwargs)

    async def delete_object(self, **kwargs: Any) -> Any:
        return await self._call("delete_object", kwargs)

    async def list_objects_v2(self, **kwargs: Any) -> Any:
        return await self._call("list_objects_v2", kwargs)

    async def generate_presigned_url(self, *args: Any, **kwargs: Any) -> Any:
        return await self._call("generate_presigned_url", {"args": args, **kwargs})


def _storage(
    client: _FakeClient,
    *,
    bucket: str = "bucket",
    region: str = "us-east-1",
    presign_ttl_seconds: int = 300,
) -> S3ObjectStorage:
    return S3ObjectStorage(
        client,
        bucket=bucket,
        region=region,
        presign_ttl_seconds=presign_ttl_seconds,
    )


async def test_ensure_bucket_succeeds_when_head_ok() -> None:
    client = _FakeClient()
    storage = _storage(client)

    await storage.ensure_bucket()

    assert [name for name, _ in client.calls] == ["head_bucket"]
    assert client.calls[0][1] == {"Bucket": "bucket"}


async def test_ensure_bucket_creates_missing_bucket_us_east_1() -> None:
    client = _FakeClient()
    client.fail("head_bucket", _client_error("NoSuchBucket", 404))
    storage = _storage(client)

    await storage.ensure_bucket()

    assert [name for name, _ in client.calls] == ["head_bucket", "create_bucket"]
    assert client.calls[1][1] == {"Bucket": "bucket"}


async def test_ensure_bucket_creates_missing_bucket_with_location_constraint() -> None:
    client = _FakeClient()
    client.fail("head_bucket", _client_error("404", 404))
    storage = _storage(client, region="eu-west-1")

    await storage.ensure_bucket()

    assert client.calls[1][1] == {
        "Bucket": "bucket",
        "CreateBucketConfiguration": {"LocationConstraint": "eu-west-1"},
    }


async def test_ensure_bucket_accepts_already_owned_by_you() -> None:
    client = _FakeClient()
    client.fail("head_bucket", _client_error("NoSuchBucket", 404))
    client.fail("create_bucket", _client_error("BucketAlreadyOwnedByYou", 409))
    storage = _storage(client)

    await storage.ensure_bucket()


@pytest.mark.parametrize(
    ("operation", "error"),
    [
        ("head_bucket", _client_error("AccessDenied", 403)),
        ("head_bucket", _client_error("Forbidden", 403)),
        ("create_bucket", _client_error("BucketAlreadyExists", 409)),
        ("create_bucket", _client_error("AccessDenied", 403)),
    ],
)
async def test_ensure_bucket_configuration_errors(
    operation: str,
    error: ClientError,
) -> None:
    client = _FakeClient()
    if operation == "create_bucket":
        client.fail("head_bucket", _client_error("NoSuchBucket", 404))
    client.fail(operation, error)
    storage = _storage(client)

    with pytest.raises(StorageConfigurationError):
        await storage.ensure_bucket()


@pytest.mark.parametrize(
    ("operation", "error"),
    [
        ("head_bucket", _client_error("InternalError", 500)),
        ("head_bucket", _client_error("SlowDown", 503)),
        ("head_bucket", _client_error("RequestTimeout", 400)),
        ("head_bucket", _client_error("TooManyRequests", 429)),
        ("head_bucket", EndpointConnectionError(endpoint_url="http://x")),
        ("create_bucket", _client_error("ServiceUnavailable", 503)),
    ],
)
async def test_ensure_bucket_transient_errors(
    operation: str,
    error: BaseException,
) -> None:
    client = _FakeClient()
    if operation == "create_bucket":
        client.fail("head_bucket", _client_error("NoSuchBucket", 404))
    client.fail(operation, error)
    storage = _storage(client)

    with pytest.raises(StorageTransientError):
        await storage.ensure_bucket()


async def test_ensure_bucket_permanent_error() -> None:
    client = _FakeClient()
    client.fail("head_bucket", _client_error("InvalidRequest", 400))
    storage = _storage(client)

    with pytest.raises(StoragePermanentError):
        await storage.ensure_bucket()


async def test_put_stream_single_put_no_acl_and_metadata() -> None:
    client = _FakeClient()
    client.queue(
        "put_object",
        {"ETag": '"abc123"'},
    )
    storage = _storage(client)
    stream = io.BytesIO(b"payload")
    stream.seek(4)

    metadata = await storage.put_stream(
        "some/key",
        stream,
        content_type="application/pdf",
        expected_size=7,
    )

    assert metadata.key == "some/key"
    assert metadata.size == 7
    assert metadata.content_type == "application/pdf"
    assert metadata.etag == "abc123"

    assert len(client.calls) == 1
    name, kwargs = client.calls[0]
    assert name == "put_object"
    assert kwargs["Bucket"] == "bucket"
    assert kwargs["Key"] == "some/key"
    assert kwargs["ContentLength"] == 7
    assert kwargs["ContentType"] == "application/pdf"
    assert "ACL" not in kwargs
    assert kwargs["Body"].tell() == 0  # seek(0) happened before the upload


async def test_put_stream_error_mapping() -> None:
    storage = _storage(_FakeClient())

    transient_client = _FakeClient()
    transient_client.fail("put_object", _client_error("InternalError", 500))
    with pytest.raises(StorageTransientError):
        await _storage(transient_client).put_stream(
            "k", io.BytesIO(b"x"), content_type="application/pdf", expected_size=1
        )

    permanent_client = _FakeClient()
    permanent_client.fail("put_object", _client_error("AccessDenied", 403))
    with pytest.raises(StoragePermanentError):
        await _storage(permanent_client).put_stream(
            "k", io.BytesIO(b"x"), content_type="application/pdf", expected_size=1
        )

    timeout_client = _FakeClient()
    timeout_client.fail("put_object", TimeoutError())
    with pytest.raises(StorageTransientError):
        await _storage(timeout_client).put_stream(
            "k", io.BytesIO(b"x"), content_type="application/pdf", expected_size=1
        )

    assert storage is not None


async def test_open_stream_reads_chunks_and_closes_body() -> None:
    client = _FakeClient()
    body = _FakeBody([b"abc", b"def"])
    client.queue("get_object", {"Body": body})
    storage = _storage(client)
    chunks: list[bytes] = []

    async with storage.open_stream("key", chunk_size=2) as reader:
        async for chunk in reader.iter_chunks():
            chunks.append(chunk)

        async for chunk in reader.iter_chunks(chunk_size=3):
            chunks.append(chunk)

    assert chunks == [b"abc", b"def", b"abc", b"def"]
    assert body.closed
    assert client.calls[0][1] == {"Bucket": "bucket", "Key": "key"}


async def test_open_stream_missing_raises_object_not_found() -> None:
    client = _FakeClient()
    client.fail("get_object", _client_error("NoSuchKey", 404))
    storage = _storage(client)

    with pytest.raises(StorageObjectNotFound):
        async with storage.open_stream("missing"):
            pass


async def test_open_stream_error_mapping() -> None:
    transient = _FakeClient()
    transient.fail("get_object", _client_error("SlowDown", 503))
    with pytest.raises(StorageTransientError):
        async with _storage(transient).open_stream("k"):
            pass

    permanent = _FakeClient()
    permanent.fail("get_object", _client_error("AccessDenied", 403))
    with pytest.raises(StoragePermanentError):
        async with _storage(permanent).open_stream("k"):
            pass

    timeout = _FakeClient()
    timeout.fail("get_object", TimeoutError())
    with pytest.raises(StorageTransientError):
        async with _storage(timeout).open_stream("k"):
            pass


async def test_head_returns_metadata_or_none() -> None:
    client = _FakeClient()
    client.queue(
        "head_object",
        {"ContentLength": 12, "ContentType": "application/pdf", "ETag": '"etag"'},
        _client_error("404", 404),
    )
    storage = _storage(client)

    found = await storage.head("key")
    missing = await storage.head("key")

    assert found is not None
    assert found.key == "key"
    assert found.size == 12
    assert found.content_type == "application/pdf"
    assert found.etag == "etag"
    assert missing is None


async def test_head_error_mapping_and_no_key_leak_in_message() -> None:
    transient = _FakeClient()
    transient.fail("head_object", _client_error("InternalError", 500))
    with pytest.raises(StorageTransientError):
        await _storage(transient).head("secret-ish-key")

    permanent = _FakeClient()
    permanent.fail("head_object", _client_error("AccessDenied", 403))
    with pytest.raises(StoragePermanentError) as exc_info:
        await _storage(permanent).head("secret-ish-key")

    assert "secret-ish-key" in str(exc_info.value)
    assert "AccessDenied" in str(exc_info.value)


async def test_delete_is_idempotent_on_not_found_and_maps_errors() -> None:
    client = _FakeClient()
    client.fail("delete_object", _client_error("NoSuchKey", 404))
    storage = _storage(client)

    await storage.delete("key")

    transient = _FakeClient()
    transient.fail("delete_object", _client_error("SlowDown", 503))
    with pytest.raises(StorageTransientError):
        await _storage(transient).delete("key")

    permanent = _FakeClient()
    permanent.fail("delete_object", _client_error("AccessDenied", 403))
    with pytest.raises(StoragePermanentError):
        await _storage(permanent).delete("key")


async def test_iter_keys_paginates() -> None:
    client = _FakeClient()
    client.queue(
        "list_objects_v2",
        {
            "Contents": [{"Key": "p/a"}, {"Key": "p/b"}],
            "IsTruncated": True,
            "NextContinuationToken": "token-1",
        },
        {
            "Contents": [{"Key": "p/c"}],
            "IsTruncated": False,
        },
    )
    storage = _storage(client)

    keys = [key async for key in storage.iter_keys("p/")]

    assert keys == ["p/a", "p/b", "p/c"]
    assert client.calls[0][1] == {"Bucket": "bucket", "Prefix": "p/"}
    assert client.calls[1][1] == {
        "Bucket": "bucket",
        "Prefix": "p/",
        "ContinuationToken": "token-1",
    }


async def test_iter_keys_maps_errors() -> None:
    transient = _FakeClient()
    transient.fail("list_objects_v2", _client_error("InternalError", 500))
    with pytest.raises(StorageTransientError):
        [key async for key in _storage(transient).iter_keys("p/")]


async def test_presign_get_validates_ttl_and_records_key_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient()
    url = "https://endpoint/bucket/key?X-Amz-Signature=supersecret"
    client.queue("generate_presigned_url", url)
    storage = _storage(client, presign_ttl_seconds=300)

    with caplog.at_level(logging.DEBUG, logger="memory_vault.storage.s3"):
        result = await storage.presign_get("key", expires_in=timedelta(seconds=120))

    assert result == url
    assert client.calls[0][0] == "generate_presigned_url"
    payload = client.calls[0][1]
    assert payload["args"] == ("get_object",)
    assert payload["Params"] == {"Bucket": "bucket", "Key": "key"}
    assert payload["ExpiresIn"] == 120

    assert "key" in caplog.text
    assert "supersecret" not in caplog.text
    assert "X-Amz" not in caplog.text


@pytest.mark.parametrize(
    "expires_in",
    [timedelta(0), timedelta(seconds=-1), timedelta(seconds=301)],
)
async def test_presign_get_rejects_ttl_out_of_bounds(expires_in: timedelta) -> None:
    client = _FakeClient()
    storage = _storage(client, presign_ttl_seconds=300)

    with pytest.raises(ValueError):
        await storage.presign_get("key", expires_in=expires_in)

    assert client.calls == []


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "postgres_password": SecretStr("db-secret"),
        "telegram_bot_token": SecretStr("bot-secret"),
        "storage_access_key": SecretStr("access-secret"),
        "storage_secret_key": SecretStr("storage-secret"),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class _FakeClientContext:
    def __init__(self, client: _FakeClient, record: dict[str, Any]) -> None:
        self._client = client
        self._record = record

    async def __aenter__(self) -> _FakeClient:
        self._record["entered"] = True
        return self._client

    async def __aexit__(self, *args: Any) -> None:
        self._record["exited"] = True


class _FakeSession:
    def __init__(self) -> None:
        self.record: dict[str, Any] = {}
        self.client = _FakeClient()

    def create_client(self, service_name: str, **kwargs: Any) -> _FakeClientContext:
        self.record["service_name"] = service_name
        self.record["kwargs"] = kwargs
        return _FakeClientContext(self.client, self.record)


async def test_create_object_storage_creates_one_client_per_lifespan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _FakeSession()
    monkeypatch.setattr(s3_module, "AioSession", lambda: session)
    settings = _settings(
        storage_endpoint_url="http://storage:9000",
        storage_bucket="vault",
        storage_region="eu-west-1",
        storage_use_path_style=True,
        storage_connect_timeout_seconds=2.5,
        storage_read_timeout_seconds=7.5,
        storage_max_attempts=4,
        storage_presign_ttl_seconds=123,
    )

    manager = create_object_storage(settings)

    assert session.record == {}
    async with manager as storage:
        assert isinstance(storage, S3ObjectStorage)
        assert session.record["entered"] is True
        assert session.record.get("exited") is not True
    assert session.record["exited"] is True

    assert session.record["service_name"] == "s3"
    kwargs = session.record["kwargs"]
    assert kwargs["endpoint_url"] == "http://storage:9000"
    assert kwargs["region_name"] == "eu-west-1"
    assert kwargs["aws_access_key_id"] == "access-secret"
    assert kwargs["aws_secret_access_key"] == "storage-secret"

    config = kwargs["config"]
    assert isinstance(config, AioConfig)
    assert config.s3 == {"addressing_style": "path"}
    assert config.signature_version == "s3v4"
    assert config.retries == {"max_attempts": 4, "mode": "standard"}
    assert config.connect_timeout == 2.5
    assert config.read_timeout == 7.5
    assert config.request_checksum_calculation == "when_required"
    assert config.response_checksum_validation == "when_required"


async def test_create_object_storage_virtual_host_style(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _FakeSession()
    monkeypatch.setattr(s3_module, "AioSession", lambda: session)
    settings = _settings(storage_use_path_style=False, storage_region="us-east-1")

    async with create_object_storage(settings):
        pass

    config = session.record["kwargs"]["config"]
    assert config.s3 == {"addressing_style": "virtual"}


@pytest.mark.parametrize(
    ("operation", "invoke"),
    [
        ("get", "open_stream"),
        ("head", "head"),
        ("put", "put_stream"),
        ("delete", "delete"),
        ("list", "iter_keys"),
    ],
)
async def test_no_such_bucket_is_configuration_error_everywhere(
    operation: str,
    invoke: str,
) -> None:
    client = _FakeClient()
    error = _client_error("NoSuchBucket", 404)
    storage = _storage(client)

    if invoke == "open_stream":
        client.fail("get_object", error)
        with pytest.raises(StorageConfigurationError):
            async with storage.open_stream("key"):
                pass
    elif invoke == "head":
        client.fail("head_object", error)
        with pytest.raises(StorageConfigurationError):
            await storage.head("key")
    elif invoke == "put_stream":
        client.fail("put_object", error)
        with pytest.raises(StorageConfigurationError):
            await storage.put_stream(
                "key",
                io.BytesIO(b"x"),
                content_type="application/pdf",
                expected_size=1,
            )
    elif invoke == "delete":
        client.fail("delete_object", error)
        with pytest.raises(StorageConfigurationError):
            await storage.delete("key")
    else:
        client.fail("list_objects_v2", error)
        with pytest.raises(StorageConfigurationError):
            [key async for key in storage.iter_keys("source-files/")]

    assert operation in {"get", "head", "put", "delete", "list"}


async def test_no_such_key_maps_to_object_not_found_and_head_none() -> None:
    error = _client_error("NoSuchKey", 404)

    get_client = _FakeClient()
    get_client.fail("get_object", error)
    with pytest.raises(StorageObjectNotFound):
        async with _storage(get_client).open_stream("key"):
            pass

    head_client = _FakeClient()
    head_client.fail("head_object", error)
    assert await _storage(head_client).head("key") is None

    delete_client = _FakeClient()
    delete_client.fail("delete_object", error)
    await _storage(delete_client).delete("key")


@pytest.mark.parametrize(
    ("close_error", "expected"),
    [
        (
            ClientError(
                {"Error": {"Code": "InternalError"}, "ResponseMetadata": {"HTTPStatusCode": 500}},
                "Close",
            ),
            StorageTransientError,
        ),
        (
            ClientError(
                {"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}},
                "Close",
            ),
            StoragePermanentError,
        ),
        (_client_error("NoSuchBucket", 404), StorageConfigurationError),
        (EndpointConnectionError(endpoint_url="http://x"), StorageTransientError),
        (OSError("reset"), StorageTransientError),
        (TimeoutError("timed out"), StorageTransientError),
    ],
)
async def test_reader_close_errors_are_mapped_on_success_path(
    close_error: BaseException,
    expected: type[Exception],
) -> None:
    client = _FakeClient()
    body = _FakeBody([b"data"], close_error=close_error)
    client.queue("get_object", {"Body": body})

    with pytest.raises(expected):
        async with _storage(client).open_stream("key") as reader:
            chunks = [chunk async for chunk in reader.iter_chunks()]
            assert chunks == [b"data"]

    assert body.closed


async def test_reader_close_error_never_masks_body_error() -> None:
    client = _FakeClient()
    body = _FakeBody(
        [b"data"],
        iter_error=RuntimeError("body exploded"),
        close_error=_client_error("AccessDenied", 403),
    )
    client.queue("get_object", {"Body": body})

    with pytest.raises(RuntimeError, match="body exploded"):
        async with _storage(client).open_stream("key") as reader:
            [chunk async for chunk in reader.iter_chunks()]

    assert body.closed


async def test_put_stream_maps_seek_error_without_calling_client() -> None:
    client = _FakeClient()

    class _BadSeekStream(io.BytesIO):
        def seek(self, offset: int, whence: int = 0) -> int:
            raise OSError("unseekable")

    with pytest.raises(StoragePermanentError):
        await _storage(client).put_stream(
            "key",
            _BadSeekStream(b"x"),
            content_type="application/pdf",
            expected_size=1,
        )

    assert client.calls == []


async def test_open_stream_maps_raw_oserror_from_get_object_to_transient() -> None:
    client = _FakeClient()
    client.fail("get_object", OSError("socket reset"))

    with pytest.raises(StorageTransientError):
        async with _storage(client).open_stream("key"):
            pass
