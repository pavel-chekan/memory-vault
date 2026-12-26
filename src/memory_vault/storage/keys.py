"""Deterministic object key construction for stored source files."""

import uuid


def make_source_file_key(user_id: uuid.UUID, source_file_id: uuid.UUID) -> str:
    """Return the UUID-only storage key for a source file's original bytes."""
    return f"source-files/{user_id}/{source_file_id}/original"
