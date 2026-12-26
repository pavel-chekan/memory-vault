"""Gated integration test against a real S3-compatible Silo/MinIO instance.

Set ``SILO_TEST_ENDPOINT``, ``SILO_TEST_BUCKET``, ``SILO_TEST_ACCESS_KEY`` and
``SILO_TEST_SECRET_KEY`` to run. Skipped by default: the default suite requires
no network or object store.
"""

import io
import os
import uuid
from datetime import timedelta

import httpx
import pytest
from pydantic import SecretStr

from memory_vault.config import Settings
from memory_vault.storage.s3 import create_object_storage

pytestmark = pytest.mark.silo


def _silo_settings() -> Settings | None:
    endpoint = os.getenv("SILO_TEST_ENDPOINT")
    bucket = os.getenv("SILO_TEST_BUCKET")
    access_key = os.getenv("SILO_TEST_ACCESS_KEY")
    secret_key = os.getenv("SILO_TEST_SECRET_KEY")

    if not (endpoint and bucket and access_key and secret_key):
        return None

    return Settings(
        postgres_password=SecretStr("unused"),
        telegram_bot_token=SecretStr("unused"),
        storage_endpoint_url=endpoint,
        storage_bucket=bucket,
        storage_region="us-east-1",
        storage_access_key=SecretStr(access_key),
        storage_secret_key=SecretStr(secret_key),
        storage_use_path_style=True,
        storage_ensure_bucket=True,
        storage_presign_ttl_seconds=120,
    )


async def test_s3_storage_roundtrip_against_real_silo() -> None:
    settings = _silo_settings()
    if settings is None:
        pytest.skip("SILO_TEST_* environment variables are not set")

    key = f"source-files/{uuid.uuid4()}/{uuid.uuid4()}/original"
    payload = b"%PDF-1.4\nsilo integration payload\n"

    async with create_object_storage(settings) as storage:
        await storage.ensure_bucket()

        try:
            metadata = await storage.put_stream(
                key,
                io.BytesIO(payload),
                content_type="application/pdf",
                expected_size=len(payload),
            )
            assert metadata.key == key
            assert metadata.size == len(payload)
            assert metadata.content_type == "application/pdf"

            head = await storage.head(key)
            assert head is not None
            assert head.key == key
            assert head.size == len(payload)
            assert head.content_type == "application/pdf"
            assert head.etag

            chunks: list[bytes] = []
            async with storage.open_stream(key, chunk_size=4) as reader:
                async for chunk in reader.iter_chunks():
                    chunks.append(chunk)
            assert b"".join(chunks) == payload

            keys = [candidate async for candidate in storage.iter_keys(key.rsplit("/", 1)[0])]
            assert key in keys

            url = await storage.presign_get(key, expires_in=timedelta(seconds=30))
            assert key in url
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(url)
            assert response.status_code == 200
            assert response.content == payload

            await storage.delete(key)
            assert await storage.head(key) is None
        finally:
            await storage.delete(key)
