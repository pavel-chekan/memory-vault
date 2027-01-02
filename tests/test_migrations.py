import asyncio
import os
import re
import uuid
from pathlib import Path
from typing import Any

import asyncpg
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import URL
from sqlalchemy.ext.asyncio import create_async_engine

from memory_vault.config import get_settings
from memory_vault.content.extraction.types import ExtractionStatus, ExtractorType
from memory_vault.models import Base
from memory_vault.models.knowledge_item import KnowledgeSourceType

SCRATCH_DB_ENV = "POSTGRES_MIGRATION_TEST_DB"
DEFAULT_SCRATCH_DB = "memory_vault_migration_test"
FORBIDDEN_NAMES = {"memory_vault_test"}

SCRIPT_LOCATION = Path(__file__).resolve().parent.parent / "alembic"


def _scratch_settings(scratch_db: str):
    current = get_settings()
    return current.model_copy(update={"postgres_db": scratch_db})


async def _connect_to(settings, database: str | None = None) -> asyncpg.Connection:
    return await asyncpg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
        database=database or settings.postgres_db,
    )


async def _current_database(connection: asyncpg.Connection) -> str:
    return await connection.fetchval("SELECT current_database()")


async def _create_scratch(scratch_db: str) -> None:
    """Create scratch DB. Raises only unavailable-infrastructure errors."""
    app_settings = get_settings()
    try:
        connection = await _connect_to(app_settings)
    except Exception as exc:
        # Cannot connect at all: skip, but only this class of infrastructure failure.
        raise _InfraError(f"cannot connect: {exc}") from exc
    try:
        exists = await connection.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1", scratch_db
        )
        if not exists:
            await connection.execute(f'CREATE DATABASE "{scratch_db}"')
    except Exception as exc:
        # CREATE DATABASE denied (or similar infrastructure-level): skip.
        raise _InfraError(f"cannot create scratch: {exc}") from exc
    finally:
        await connection.close()


class _InfraError(Exception):
    pass


async def _drop_scratch(scratch_db: str) -> None:
    app_settings = get_settings()
    try:
        connection = await _connect_to(app_settings)
    except Exception:
        return
    try:
        await connection.execute(f'DROP DATABASE IF EXISTS "{scratch_db}" WITH (FORCE)')
    except Exception:
        pass
    finally:
        await connection.close()


async def _reflect_knowledge_items(scratch_db: str) -> dict[str, Any]:
    app_settings = get_settings()
    connection = await _connect_to(app_settings, database=scratch_db)
    try:
        columns = await connection.fetch(
            """
            SELECT column_name, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_name = 'knowledge_items'
            """
        )
        fk_targets = await connection.fetch(
            """
            SELECT con.conname, rel.relname AS referred_table,
                   (SELECT string_agg(att.attname, ',')
                    FROM unnest(con.conkey) AS k(attnum)
                    JOIN pg_attribute att
                    ON att.attrelid = con.conrelid AND att.attnum = k.attnum) AS constrained_cols
            FROM pg_constraint con
            JOIN pg_class rel ON rel.oid = con.confrelid
            JOIN pg_class source ON source.oid = con.conrelid
            WHERE source.relname = 'knowledge_items' AND con.contype = 'f'
            """
        )
        source_type_check = await connection.fetchval(
            """
            SELECT pg_get_constraintdef(oid)
            FROM pg_constraint
            WHERE conrelid = 'knowledge_items'::regclass
              AND contype = 'c'
              AND pg_get_constraintdef(oid) ILIKE '%source_type%'
            """
        )
        uniques = await connection.fetch(
            """
            SELECT c.conname,
                   (SELECT string_agg(att.attname, ',')
                    FROM pg_attribute att
                    WHERE att.attrelid = 'knowledge_items'::regclass
                      AND att.attnum = ANY(c.conkey)
                      AND NOT att.attisdropped) AS columns
            FROM pg_constraint c
            WHERE c.conrelid = 'knowledge_items'::regclass
              AND c.contype = 'u'
            """
        )
        return {
            "columns": {row["column_name"]: row for row in columns},
            "fks": {row["conname"]: row for row in fk_targets},
            "source_type_check": source_type_check,
            "uniques": {row["conname"]: row["columns"] for row in uniques},
        }
    finally:
        await connection.close()


async def _reflect_content_extractions(scratch_db: str) -> dict[str, Any]:
    app_settings = get_settings()
    connection = await _connect_to(app_settings, database=scratch_db)
    try:
        columns = await connection.fetch(
            """
            SELECT column_name, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_name = 'content_extractions'
            """
        )
        fk_targets = await connection.fetch(
            """
            SELECT con.conname, rel.relname AS referred_table,
                   pg_get_constraintdef(con.oid) AS definition,
                   (SELECT string_agg(att.attname, ',')
                    FROM unnest(con.conkey) AS k(attnum)
                    JOIN pg_attribute att
                    ON att.attrelid = con.conrelid AND att.attnum = k.attnum) AS constrained_cols
            FROM pg_constraint con
            JOIN pg_class rel ON rel.oid = con.confrelid
            JOIN pg_class source ON source.oid = con.conrelid
            WHERE source.relname = 'content_extractions' AND con.contype = 'f'
            """
        )
        checks = await connection.fetch(
            """
            SELECT con.conname, pg_get_constraintdef(con.oid) AS definition
            FROM pg_constraint con
            WHERE con.conrelid = 'content_extractions'::regclass
              AND con.contype = 'c'
            """
        )
        indexes = await connection.fetch(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE tablename = 'content_extractions'
            """
        )
        return {
            "columns": {row["column_name"]: row for row in columns},
            "fks": {row["conname"]: row for row in fk_targets},
            "checks": {row["conname"]: row["definition"] for row in checks},
            "indexes": {row["indexname"]: row["indexdef"] for row in indexes},
        }
    finally:
        await connection.close()


async def _reflect_source_files(scratch_db: str) -> dict[str, Any]:
    app_settings = get_settings()
    connection = await _connect_to(app_settings, database=scratch_db)
    try:
        columns = await connection.fetch(
            """
            SELECT column_name, is_nullable, column_default, data_type
            FROM information_schema.columns
            WHERE table_name = 'source_files'
            """
        )
        fk_targets = await connection.fetch(
            """
            SELECT con.conname, rel.relname AS referred_table,
                   pg_get_constraintdef(con.oid) AS definition,
                   (SELECT string_agg(att.attname, ',')
                    FROM unnest(con.conkey) AS k(attnum)
                    JOIN pg_attribute att
                    ON att.attrelid = con.conrelid AND att.attnum = k.attnum) AS constrained_cols
            FROM pg_constraint con
            JOIN pg_class rel ON rel.oid = con.confrelid
            JOIN pg_class source ON source.oid = con.conrelid
            WHERE source.relname = 'source_files' AND con.contype = 'f'
            """
        )
        checks = await connection.fetch(
            """
            SELECT con.conname, pg_get_constraintdef(con.oid) AS definition
            FROM pg_constraint con
            WHERE con.conrelid = 'source_files'::regclass
              AND con.contype = 'c'
            """
        )
        uniques = await connection.fetch(
            """
            SELECT c.conname,
                   (SELECT string_agg(att.attname, ',')
                    FROM pg_attribute att
                    WHERE att.attrelid = 'source_files'::regclass
                      AND att.attnum = ANY(c.conkey)
                      AND NOT att.attisdropped) AS columns
            FROM pg_constraint c
            WHERE c.conrelid = 'source_files'::regclass
              AND c.contype = 'u'
            """
        )
        indexes = await connection.fetch(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE tablename = 'source_files'
            """
        )
        return {
            "columns": {row["column_name"]: row for row in columns},
            "fks": {row["conname"]: row for row in fk_targets},
            "checks": {row["conname"]: row["definition"] for row in checks},
            "uniques": {row["conname"]: row["columns"] for row in uniques},
            "indexes": {row["indexname"]: row["indexdef"] for row in indexes},
        }
    finally:
        await connection.close()


async def _reflect_chunking_tables(scratch_db: str) -> dict[str, dict[str, Any]]:
    app_settings = get_settings()
    connection = await _connect_to(app_settings, database=scratch_db)
    try:
        result: dict[str, dict[str, Any]] = {}
        for table in ("content_chunk_sets", "content_chunks"):
            columns = await connection.fetch(
                """
                SELECT column_name, is_nullable, column_default
                FROM information_schema.columns
                WHERE table_name = $1
                """,
                table,
            )
            fks = await connection.fetch(
                """
                SELECT con.conname, rel.relname AS referred_table,
                       pg_get_constraintdef(con.oid) AS definition,
                       (SELECT string_agg(att.attname, ',')
                        FROM unnest(con.conkey) AS k(attnum)
                        JOIN pg_attribute att
                        ON att.attrelid = con.conrelid
                        AND att.attnum = k.attnum) AS constrained_cols
                FROM pg_constraint con
                JOIN pg_class rel ON rel.oid = con.confrelid
                JOIN pg_class source ON source.oid = con.conrelid
                WHERE source.relname = $1 AND con.contype = 'f'
                """,
                table,
            )
            checks = await connection.fetch(
                """
                SELECT con.conname, pg_get_constraintdef(con.oid) AS definition
                FROM pg_constraint con
                WHERE con.conrelid = $1::regclass AND con.contype = 'c'
                """,
                table,
            )
            uniques = await connection.fetch(
                """
                SELECT c.conname,
                       (SELECT string_agg(att.attname, ',')
                        FROM pg_attribute att
                        WHERE att.attrelid = $1::regclass
                          AND att.attnum = ANY(c.conkey)
                          AND NOT att.attisdropped) AS columns
                FROM pg_constraint c
                WHERE c.conrelid = $1::regclass AND c.contype = 'u'
                """,
                table,
            )
            indexes = await connection.fetch(
                """
                SELECT indexname, indexdef
                FROM pg_indexes
                WHERE tablename = $1
                """,
                table,
            )
            result[table] = {
                "columns": {row["column_name"]: row for row in columns},
                "fks": {row["conname"]: row for row in fks},
                "checks": {row["conname"]: row["definition"] for row in checks},
                "uniques": {row["conname"]: row["columns"] for row in uniques},
                "indexes": {row["indexname"]: row["indexdef"] for row in indexes},
            }
        return result
    finally:
        await connection.close()


async def _reflect_embedding_tables(scratch_db: str) -> dict[str, dict[str, Any]]:
    app_settings = get_settings()
    connection = await _connect_to(app_settings, database=scratch_db)
    try:
        result: dict[str, dict[str, Any]] = {}
        for table in ("chunk_embedding_sets", "chunk_embeddings"):
            columns = await connection.fetch(
                """
                SELECT column_name, is_nullable, column_default, data_type,
                       udt_name, character_maximum_length
                FROM information_schema.columns
                WHERE table_name = $1
                """,
                table,
            )
            fks = await connection.fetch(
                """
                SELECT con.conname, rel.relname AS referred_table,
                       pg_get_constraintdef(con.oid) AS definition,
                       (SELECT string_agg(att.attname, ',')
                        FROM unnest(con.conkey) AS k(attnum)
                        JOIN pg_attribute att
                        ON att.attrelid = con.conrelid
                        AND att.attnum = k.attnum) AS constrained_cols
                FROM pg_constraint con
                JOIN pg_class rel ON rel.oid = con.confrelid
                JOIN pg_class source ON source.oid = con.conrelid
                WHERE source.relname = $1 AND con.contype = 'f'
                """,
                table,
            )
            checks = await connection.fetch(
                """
                SELECT con.conname, pg_get_constraintdef(con.oid) AS definition
                FROM pg_constraint con
                WHERE con.conrelid = $1::regclass AND con.contype = 'c'
                """,
                table,
            )
            uniques = await connection.fetch(
                """
                SELECT c.conname,
                       (SELECT string_agg(att.attname, ',')
                        FROM pg_attribute att
                        WHERE att.attrelid = $1::regclass
                          AND att.attnum = ANY(c.conkey)
                          AND NOT att.attisdropped) AS columns
                FROM pg_constraint c
                WHERE c.conrelid = $1::regclass AND c.contype = 'u'
                """,
                table,
            )
            indexes = await connection.fetch(
                """
                SELECT indexname, indexdef
                FROM pg_indexes
                WHERE tablename = $1
                """,
                table,
            )
            result[table] = {
                "columns": {row["column_name"]: row for row in columns},
                "fks": {row["conname"]: row for row in fks},
                "checks": {row["conname"]: row["definition"] for row in checks},
                "uniques": {row["conname"]: row["columns"] for row in uniques},
                "indexes": {row["indexname"]: row["indexdef"] for row in indexes},
            }
        return result
    finally:
        await connection.close()


async def _schema_state(scratch_db: str) -> dict[str, Any]:
    app_settings = get_settings()
    connection = await _connect_to(app_settings, database=scratch_db)
    try:
        tables = await connection.fetch(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        )
        vector_extension = await connection.fetchval(
            "SELECT count(*) FROM pg_extension WHERE extname = 'vector'"
        )
        return {
            "tables": {row["tablename"] for row in tables},
            "vector_extension": int(vector_extension or 0),
        }
    finally:
        await connection.close()


def _assert_patched(scratch_db: str, app_db: str) -> None:
    """Assert the patched settings point at the scratch DB, never at app/test DB."""
    settings = memory_vault_config_get_settings()
    assert settings.postgres_db == scratch_db
    assert settings.postgres_db != app_db
    assert settings.postgres_db != "memory_vault_test"


def memory_vault_config_get_settings():
    import memory_vault.config as cfg

    return cfg.get_settings()


def _asyncpg_guard(settings, scratch_db: str) -> None:
    async def _check() -> None:
        connection = await _connect_to(settings, database=settings.postgres_db)
        try:
            current = await _current_database(connection)
        finally:
            await connection.close()
        if current != scratch_db:
            raise AssertionError(
                f"unexpected current_database: expected {scratch_db!r}, got {current!r}"
            )

    asyncio.run(_check())


def _assert_unpatched_infra_or_fail(exc: Exception) -> None:
    if isinstance(exc, _InfraError):
        pytest.skip(f"infrastructure unavailable: {exc}")
    raise exc


def test_migration_upgrade_downgrade_reupgrade_and_reflect() -> None:
    app_db = get_settings().postgres_db

    # Pre-flight guards: fail before doing anything, never skip for this.
    raw_base = os.getenv(SCRATCH_DB_ENV, DEFAULT_SCRATCH_DB).lower()
    scratch_db = f"{raw_base}_{uuid.uuid4().hex[:12]}"
    scratch_db = scratch_db[:63]

    if raw_base == app_db or raw_base == "memory_vault_test" or scratch_db == app_db:
        pytest.fail(f"scratch DB name {scratch_db!r} must never target app or test DB")

    # Create scratch DB (skip ONLY on unavailable infrastructure).
    try:
        asyncio.run(_create_scratch(scratch_db))
    except _InfraError as exc:
        pytest.skip(f"infrastructure unavailable: {exc}")
    except Exception as exc:
        pytest.fail(f"unexpected error while preparing scratch DB: {exc}")

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            "memory_vault.config.get_settings",
            lambda: _scratch_settings(scratch_db),
        )

        # In-memory Config avoids alembic/env.py calling fileConfig on any
        # config file (it would only call fileConfig when a config file is
        # configured; an in-memory Config has none).
        config = Config()
        config.set_main_option("script_location", str(SCRIPT_LOCATION))

        try:
            # Guard before EVERY command.* call.
            _assert_patched(scratch_db, app_db)
            _asyncpg_guard(memory_vault_config_get_settings(), scratch_db)
            command.upgrade(config, "head")

            _assert_patched(scratch_db, app_db)
            _asyncpg_guard(memory_vault_config_get_settings(), scratch_db)
            command.downgrade(config, "-1")
            downgraded = asyncio.run(_schema_state(scratch_db))
            assert "chunk_embeddings" not in downgraded["tables"]
            assert "chunk_embedding_sets" not in downgraded["tables"]
            assert "content_chunks" in downgraded["tables"]
            assert downgraded["vector_extension"] == 1

            _assert_patched(scratch_db, app_db)
            command.upgrade(config, "head")
        except Exception as exc:
            # Fail (do not skip) for anything in the migration path other than
            # infrastructure issues; infra here should have already been handled.
            pytest.fail(f"migration failed: {exc}")

        # Drift check on a scratch-DB async engine from the same (patched) settings.
        settings = memory_vault_config_get_settings()
        url = URL.create(
            drivername="postgresql+asyncpg",
            username=settings.postgres_user,
            password=settings.postgres_password.get_secret_value(),
            host=settings.postgres_host,
            port=settings.postgres_port,
            database=settings.postgres_db,
        )

        async def _diff():
            engine = create_async_engine(url)
            try:
                async with engine.connect() as conn:
                    diffs = await conn.run_sync(
                        lambda c: compare_metadata(MigrationContext.configure(c), Base.metadata)
                    )
                    return diffs
            finally:
                await engine.dispose()

        diffs = asyncio.run(_diff())
        diffs = [d for d in diffs if "alembic_version" not in str(d)]
        assert diffs == [], f"model/migration drift detected: {diffs}"

        reflection = asyncio.run(_reflect_knowledge_items(scratch_db))
        extraction_reflection = asyncio.run(_reflect_content_extractions(scratch_db))
        source_file_reflection = asyncio.run(_reflect_source_files(scratch_db))
        chunking_reflection = asyncio.run(_reflect_chunking_tables(scratch_db))
        embedding_reflection = asyncio.run(_reflect_embedding_tables(scratch_db))
        schema_state = asyncio.run(_schema_state(scratch_db))
    finally:
        monkeypatch.undo()
        asyncio.run(_drop_scratch(scratch_db))

    columns = reflection["columns"]
    source_type = columns["source_type"]
    assert source_type["is_nullable"] == "NO"
    assert source_type["column_default"] is None
    assert columns["source_id"]["is_nullable"] == "NO"

    fks = reflection["fks"]
    assert len(fks) == 1
    fk = next(iter(fks.values()))
    assert fk["referred_table"] == "users"
    assert fk["constrained_cols"] == "user_id"

    check = reflection["source_type_check"]
    assert check is not None
    check_values = set(re.findall(r"'([^']+)'", str(check)))
    assert check_values == {m.value for m in KnowledgeSourceType}, check

    uniques = reflection["uniques"]
    assert len(uniques) == 1, uniques
    ((uq_name, uq_cols),) = uniques.items()
    assert uq_name == "uq_knowledge_items_user_id_source_type_source_id"
    assert set(uq_cols.split(",")) == {"user_id", "source_type", "source_id"}
    assert "uq_knowledge_items_source_type_source_id" not in uniques

    extraction_columns = extraction_reflection["columns"]

    assert "metadata" in extraction_columns
    assert "extraction_metadata" not in extraction_columns
    metadata_column = extraction_columns["metadata"]
    assert metadata_column["is_nullable"] == "NO"
    assert "{}" in str(metadata_column["column_default"])

    for column_name in ("knowledge_item_id", "status"):
        assert extraction_columns[column_name]["is_nullable"] == "NO", column_name

    for column_name in (
        "extractor_type",
        "extractor_version",
        "content",
        "content_hash",
        "empty_reason",
    ):
        assert extraction_columns[column_name]["is_nullable"] == "YES", column_name

    extraction_fks = extraction_reflection["fks"]
    assert len(extraction_fks) == 1, extraction_fks
    extraction_fk = next(iter(extraction_fks.values()))
    assert extraction_fk["referred_table"] == "knowledge_items"
    assert extraction_fk["constrained_cols"] == "knowledge_item_id"
    assert "ON DELETE CASCADE" in str(extraction_fk["definition"]).upper()

    extraction_checks = extraction_reflection["checks"]

    extractor_type_check = extraction_checks[
        "ck_content_extractions_content_extraction_extractor_type"
    ]
    assert set(re.findall(r"'([^']+)'", extractor_type_check)) == {
        member.value for member in ExtractorType
    }

    status_check = extraction_checks["ck_content_extractions_content_extraction_status"]
    assert set(re.findall(r"'([^']+)'", status_check)) == {
        member.value for member in ExtractionStatus
    }

    for constraint_name in (
        "extractor_pair_consistency",
        "extractor_version_positive",
        "terminal_has_extractor",
        "success_consistency",
        "empty_consistency",
        "failed_consistency",
    ):
        assert f"ck_content_extractions_{constraint_name}" in extraction_checks

    extraction_indexes = extraction_reflection["indexes"]

    terminal_index = extraction_indexes["uq_content_extractions_item_type_version_terminal"]
    assert "UNIQUE INDEX" in terminal_index
    for column_name in ("knowledge_item_id", "extractor_type", "extractor_version"):
        assert column_name in terminal_index
    assert "SUCCESS" in terminal_index
    assert "EMPTY" in terminal_index

    item_index = extraction_indexes["ix_content_extractions_knowledge_item_id"]
    assert "knowledge_item_id" in item_index
    assert "UNIQUE" not in item_index.upper()

    source_file_columns = source_file_reflection["columns"]

    for column_name in (
        "id",
        "user_id",
        "telegram_update_id",
        "telegram_chat_id",
        "telegram_message_id",
        "telegram_file_id",
        "telegram_file_unique_id",
        "storage_key",
        "status",
        "created_at",
        "updated_at",
    ):
        assert source_file_columns[column_name]["is_nullable"] == "NO", column_name

    for column_name in (
        "original_filename",
        "declared_mime_type",
        "declared_size_bytes",
        "detected_mime_type",
        "actual_size_bytes",
        "sha256",
        "error_code",
        "error_message",
    ):
        assert source_file_columns[column_name]["is_nullable"] == "YES", column_name

    assert "PENDING" in str(source_file_columns["status"]["column_default"])
    assert source_file_columns["sha256"]["data_type"] == "character varying"

    source_file_fks = source_file_reflection["fks"]
    assert len(source_file_fks) == 1, source_file_fks
    source_file_fk = next(iter(source_file_fks.values()))
    assert source_file_fk["referred_table"] == "users"
    assert source_file_fk["constrained_cols"] == "user_id"
    assert "ON DELETE CASCADE" in str(source_file_fk["definition"]).upper()

    source_file_checks = source_file_reflection["checks"]
    status_constraint = source_file_checks["ck_source_files_source_file_status"]
    assert set(re.findall(r"'([^']+)'", status_constraint)) == {
        "PENDING",
        "STORED",
        "FAILED",
    }

    for constraint_name in (
        "declared_size_valid",
        "actual_size_valid",
        "sha256_valid",
        "stored_consistency",
        "failed_has_error_code",
        "errors_only_when_failed",
        "failed_is_empty",
        "pending_is_empty",
        "storage_key_non_empty",
    ):
        assert f"ck_source_files_{constraint_name}" in source_file_checks

    failed_is_empty = source_file_checks["ck_source_files_failed_is_empty"]
    assert "sha256 IS NULL" in failed_is_empty
    assert "actual_size_bytes IS NULL" in failed_is_empty
    assert "detected_mime_type IS NULL" in failed_is_empty
    assert "2147483648" in source_file_checks["ck_source_files_declared_size_valid"]
    assert "20971520" in source_file_checks["ck_source_files_actual_size_valid"]

    source_file_uniques = source_file_reflection["uniques"]
    assert len(source_file_uniques) == 3, source_file_uniques
    assert set(source_file_uniques["uq_source_files_telegram_update_id"].split(",")) == {
        "telegram_update_id"
    }
    assert set(source_file_uniques["uq_source_files_chat_message"].split(",")) == {
        "telegram_chat_id",
        "telegram_message_id",
    }
    assert set(source_file_uniques["uq_source_files_storage_key"].split(",")) == {"storage_key"}

    source_file_indexes = source_file_reflection["indexes"]

    created_index = source_file_indexes["ix_source_files_user_id_created_at"]
    assert "user_id" in created_index
    assert "created_at" in created_index
    assert "UNIQUE INDEX" not in created_index.upper()

    unique_id_index = source_file_indexes["ix_source_files_user_id_telegram_file_unique_id"]
    assert "user_id" in unique_id_index
    assert "telegram_file_unique_id" in unique_id_index
    assert "UNIQUE INDEX" not in unique_id_index.upper()

    pending_index = source_file_indexes["ix_source_files_pending_updated_at"]
    assert "updated_at" in pending_index
    assert "WHERE" in pending_index.upper()
    assert "PENDING" in pending_index
    assert "UNIQUE INDEX" not in pending_index.upper()

    chunk_sets = chunking_reflection["content_chunk_sets"]
    chunk_set_columns = chunk_sets["columns"]

    for column_name in (
        "id",
        "content_extraction_id",
        "knowledge_item_id",
        "strategy_name",
        "strategy_version",
        "tokenizer_name",
        "tokenizer_version",
        "target_tokens",
        "max_tokens",
        "overlap_tokens",
        "config_hash",
        "chunk_count",
        "total_tokens",
        "source_content_hash",
        "source_metadata",
        "created_at",
        "updated_at",
    ):
        assert chunk_set_columns[column_name]["is_nullable"] == "NO", column_name
    assert chunk_set_columns["source_title"]["is_nullable"] == "YES"
    assert "{}" in str(chunk_set_columns["source_metadata"]["column_default"])

    assert len(chunk_sets["fks"]) == 2, chunk_sets["fks"]
    fks_by_column = {row["constrained_cols"]: row for row in chunk_sets["fks"].values()}
    assert fks_by_column["content_extraction_id"]["referred_table"] == "content_extractions"
    assert "ON DELETE CASCADE" in str(fks_by_column["content_extraction_id"]["definition"]).upper()
    assert fks_by_column["knowledge_item_id"]["referred_table"] == "knowledge_items"
    assert "ON DELETE CASCADE" in str(fks_by_column["knowledge_item_id"]["definition"]).upper()

    assert set(chunk_sets["checks"]) == {
        "ck_content_chunk_sets_strategy_version_positive",
        "ck_content_chunk_sets_tokenizer_version_positive",
        "ck_content_chunk_sets_target_tokens_positive",
        "ck_content_chunk_sets_max_tokens_at_least_target",
        "ck_content_chunk_sets_overlap_tokens_bounds",
        "ck_content_chunk_sets_strategy_name_non_empty",
        "ck_content_chunk_sets_tokenizer_name_non_empty",
        "ck_content_chunk_sets_config_hash_valid",
        "ck_content_chunk_sets_source_content_hash_valid",
        "ck_content_chunk_sets_chunk_count_positive",
        "ck_content_chunk_sets_total_tokens_non_negative",
        "ck_content_chunk_sets_source_metadata_object",
    }
    assert set(chunk_sets["uniques"]) == {"uq_content_chunk_sets_extraction_config"}
    assert set(chunk_sets["uniques"]["uq_content_chunk_sets_extraction_config"].split(",")) == {
        "content_extraction_id",
        "config_hash",
    }
    assert "ix_content_chunk_sets_knowledge_item_id" in chunk_sets["indexes"]
    assert "knowledge_item_id" in chunk_sets["indexes"]["ix_content_chunk_sets_knowledge_item_id"]

    chunks = chunking_reflection["content_chunks"]
    chunk_columns = chunks["columns"]
    assert "metadata" in chunk_columns
    assert "chunk_metadata" not in chunk_columns
    for column_name in (
        "id",
        "chunk_set_id",
        "chunk_index",
        "content",
        "content_hash",
        "token_count",
        "start_char",
        "end_char",
        "heading_path",
        "metadata",
        "created_at",
        "updated_at",
    ):
        assert chunk_columns[column_name]["is_nullable"] == "NO", column_name
    assert chunk_columns["page_start"]["is_nullable"] == "YES"
    assert chunk_columns["page_end"]["is_nullable"] == "YES"
    assert "[]" in str(chunk_columns["heading_path"]["column_default"])
    assert "{}" in str(chunk_columns["metadata"]["column_default"])

    assert len(chunks["fks"]) == 1, chunks["fks"]
    chunk_fk = next(iter(chunks["fks"].values()))
    assert chunk_fk["referred_table"] == "content_chunk_sets"
    assert chunk_fk["constrained_cols"] == "chunk_set_id"
    assert "ON DELETE CASCADE" in str(chunk_fk["definition"]).upper()

    assert set(chunks["checks"]) == {
        "ck_content_chunks_chunk_index_non_negative",
        "ck_content_chunks_content_non_empty",
        "ck_content_chunks_content_length_matches_span",
        "ck_content_chunks_start_char_non_negative",
        "ck_content_chunks_end_char_positive_span",
        "ck_content_chunks_token_count_non_negative",
        "ck_content_chunks_content_hash_valid",
        "ck_content_chunks_page_pair_consistency",
        "ck_content_chunks_page_start_positive",
        "ck_content_chunks_page_end_ordering",
        "ck_content_chunks_heading_path_array",
        "ck_content_chunks_metadata_object",
    }
    assert set(chunks["uniques"]) == {"uq_content_chunks_set_index"}
    assert set(chunks["uniques"]["uq_content_chunks_set_index"].split(",")) == {
        "chunk_set_id",
        "chunk_index",
    }

    assert schema_state["vector_extension"] == 1
    assert "chunk_embeddings" in schema_state["tables"]
    assert "chunk_embedding_sets" in schema_state["tables"]

    embedding_sets = embedding_reflection["chunk_embedding_sets"]
    embedding_set_columns = embedding_sets["columns"]
    for column_name in (
        "id",
        "chunk_set_id",
        "provider",
        "model",
        "dimensions",
        "spec_hash",
        "created_at",
        "updated_at",
    ):
        assert embedding_set_columns[column_name]["is_nullable"] == "NO", column_name
    assert embedding_set_columns["completed_at"]["is_nullable"] == "YES"
    assert embedding_set_columns["provider"]["character_maximum_length"] == 64
    assert embedding_set_columns["model"]["character_maximum_length"] == 128
    assert embedding_set_columns["spec_hash"]["character_maximum_length"] == 64
    assert embedding_set_columns["dimensions"]["data_type"] == "integer"
    assert "now()" in str(embedding_set_columns["created_at"]["column_default"])
    assert "now()" in str(embedding_set_columns["updated_at"]["column_default"])

    assert len(embedding_sets["fks"]) == 1, embedding_sets["fks"]
    embedding_set_fk = next(iter(embedding_sets["fks"].values()))
    assert embedding_set_fk["referred_table"] == "content_chunk_sets"
    assert embedding_set_fk["constrained_cols"] == "chunk_set_id"
    assert "ON DELETE CASCADE" in str(embedding_set_fk["definition"]).upper()

    assert set(embedding_sets["checks"]) == {
        "ck_chunk_embedding_sets_provider_non_empty",
        "ck_chunk_embedding_sets_model_non_empty",
        "ck_chunk_embedding_sets_dimensions_positive",
        "ck_chunk_embedding_sets_spec_hash_valid",
    }
    assert set(embedding_sets["uniques"]) == {"uq_chunk_embedding_sets_chunk_set_spec"}
    assert set(embedding_sets["uniques"]["uq_chunk_embedding_sets_chunk_set_spec"].split(",")) == {
        "chunk_set_id",
        "spec_hash",
    }
    assert "ix_chunk_embedding_sets_spec_completed" in embedding_sets["indexes"]
    partial_index = embedding_sets["indexes"]["ix_chunk_embedding_sets_spec_completed"]
    assert "spec_hash" in partial_index
    assert "WHERE" in partial_index.upper()
    assert "completed_at IS NOT NULL" in partial_index
    assert "UNIQUE INDEX" not in partial_index.upper()
    assert "hnsw" not in partial_index.lower()
    assert "ivfflat" not in partial_index.lower()

    embeddings = embedding_reflection["chunk_embeddings"]
    embedding_columns = embeddings["columns"]
    for column_name in (
        "id",
        "embedding_set_id",
        "chunk_id",
        "dimensions",
        "embedding",
        "chunk_content_hash",
        "created_at",
        "updated_at",
    ):
        assert embedding_columns[column_name]["is_nullable"] == "NO", column_name
    assert embedding_columns["embedding"]["data_type"] == "USER-DEFINED"
    assert embedding_columns["embedding"]["udt_name"] == "vector"
    assert embedding_columns["chunk_content_hash"]["character_maximum_length"] == 64
    assert embedding_columns["dimensions"]["data_type"] == "integer"

    assert len(embeddings["fks"]) == 2, embeddings["fks"]
    embedding_fks = {row["constrained_cols"]: row for row in embeddings["fks"].values()}
    assert embedding_fks["embedding_set_id"]["referred_table"] == "chunk_embedding_sets"
    assert "ON DELETE CASCADE" in str(embedding_fks["embedding_set_id"]["definition"]).upper()
    assert embedding_fks["chunk_id"]["referred_table"] == "content_chunks"
    assert "ON DELETE CASCADE" in str(embedding_fks["chunk_id"]["definition"]).upper()

    assert set(embeddings["checks"]) == {
        "ck_chunk_embeddings_dimensions_positive",
        "ck_chunk_embeddings_embedding_dimensions_match",
        "ck_chunk_embeddings_chunk_content_hash_valid",
    }
    dimensions_match = embeddings["checks"]["ck_chunk_embeddings_embedding_dimensions_match"]
    assert "vector_dims(embedding)" in dimensions_match
    assert "dimensions" in dimensions_match
    assert set(embeddings["uniques"]) == {"uq_chunk_embeddings_set_chunk"}
    assert set(embeddings["uniques"]["uq_chunk_embeddings_set_chunk"].split(",")) == {
        "embedding_set_id",
        "chunk_id",
    }
    assert "ix_chunk_embeddings_chunk_id" in embeddings["indexes"]
    chunk_index = embeddings["indexes"]["ix_chunk_embeddings_chunk_id"]
    assert "chunk_id" in chunk_index
    assert "UNIQUE INDEX" not in chunk_index.upper()
    for index_name, indexdef in embeddings["indexes"].items():
        assert "hnsw" not in indexdef.lower(), index_name
        assert "ivfflat" not in indexdef.lower(), index_name
