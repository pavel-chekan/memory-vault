"""Storage contracts, errors and key helpers.

This package intentionally does not import the concrete S3 adapter, so it
remains importable without ``aiobotocore``. Import
``memory_vault.storage.s3`` explicitly where the adapter is needed.
"""

from memory_vault.storage.errors import (
    StorageConfigurationError,
    StorageError,
    StorageObjectNotFound,
    StoragePermanentError,
    StorageTransientError,
)
from memory_vault.storage.keys import make_source_file_key
from memory_vault.storage.protocol import (
    DEFAULT_CHUNK_SIZE,
    ObjectMetadata,
    ObjectReader,
    ObjectStorage,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "ObjectMetadata",
    "ObjectReader",
    "ObjectStorage",
    "StorageConfigurationError",
    "StorageError",
    "StorageObjectNotFound",
    "StoragePermanentError",
    "StorageTransientError",
    "make_source_file_key",
]
