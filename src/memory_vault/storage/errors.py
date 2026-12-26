"""Storage error taxonomy.

Every storage failure is a ``StorageError`` carrying a machine-readable
``code`` and an optional ``message``. Adapters (see ``storage.s3``) must map
all third-party exceptions to this hierarchy so callers never depend on a
specific client library.

- ``StorageObjectNotFound``: the requested object does not exist.
- ``StorageTransientError``: retryable failure (connection, timeout, 5xx, 429).
- ``StoragePermanentError``: non-retryable failure (4xx other than 404/429).
- ``StorageConfigurationError``: bucket/configuration problem, for example a
  forbidden bucket or a conflicting bucket owned by another account.
"""


class StorageError(Exception):
    """Base storage error; exposes ``code`` and ``message``."""

    code: str = "STORAGE_ERROR"

    def __init__(self, message: str | None = None) -> None:
        self.message = message
        super().__init__(message or self.code)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}" if self.message else self.code


class StorageObjectNotFound(StorageError):
    code = "STORAGE_OBJECT_NOT_FOUND"


class StorageTransientError(StorageError):
    code = "STORAGE_TRANSIENT"


class StoragePermanentError(StorageError):
    code = "STORAGE_PERMANENT"


class StorageConfigurationError(StorageError):
    code = "STORAGE_CONFIGURATION_ERROR"
