import uuid

import pytest

from memory_vault.storage import (
    StorageConfigurationError,
    StorageError,
    StorageObjectNotFound,
    StoragePermanentError,
    StorageTransientError,
    make_source_file_key,
)
from memory_vault.storage.errors import (
    StorageConfigurationError as ErrorsConfiguration,
)
from memory_vault.storage.keys import make_source_file_key as keys_make_source_file_key
from memory_vault.storage.protocol import (
    ObjectMetadata,
    ObjectReader,
    ObjectStorage,
)
from memory_vault.storage.protocol import (
    ObjectStorage as ProtocolObjectStorage,
)


def test_storage_package_reexports_contract_symbols() -> None:
    assert StorageConfigurationError is ErrorsConfiguration
    assert make_source_file_key is keys_make_source_file_key
    assert ObjectStorage is ProtocolObjectStorage


def test_error_codes_and_str() -> None:
    assert StorageError("boom").code == "STORAGE_ERROR"
    assert str(StorageError("boom")) == "STORAGE_ERROR: boom"
    assert str(StorageError()) == "STORAGE_ERROR"
    assert StorageObjectNotFound().code == "STORAGE_OBJECT_NOT_FOUND"
    assert StorageTransientError().code == "STORAGE_TRANSIENT"
    assert StoragePermanentError().code == "STORAGE_PERMANENT"
    assert StorageConfigurationError().code == "STORAGE_CONFIGURATION_ERROR"
    assert str(StorageTransientError("later")) == "STORAGE_TRANSIENT: later"
    assert isinstance(StorageObjectNotFound(), StorageError)


def test_error_hierarchy() -> None:
    for error_type in (
        StorageObjectNotFound,
        StorageTransientError,
        StoragePermanentError,
        StorageConfigurationError,
    ):
        assert issubclass(error_type, StorageError)


def test_make_source_file_key_is_deterministic_and_uuid_only() -> None:
    user_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
    file_id = uuid.UUID("22222222-2222-2222-2222-222222222222")

    assert make_source_file_key(user_id, file_id) == (
        "source-files/11111111-1111-1111-1111-111111111111/"
        "22222222-2222-2222-2222-222222222222/original"
    )
    assert make_source_file_key(user_id, file_id) == make_source_file_key(user_id, file_id)


def test_object_metadata_is_frozen() -> None:
    metadata = ObjectMetadata(key="k", size=1, content_type="application/pdf", etag="e")

    with pytest.raises(AttributeError):
        metadata.key = "other"  # type: ignore[misc]


def test_fake_object_storage_satisfies_protocols() -> None:
    from fakes.storage import FakeObjectStorage

    storage = FakeObjectStorage()

    assert isinstance(storage, ObjectStorage)
    assert isinstance(storage.open_stream("missing"), ObjectReader)
