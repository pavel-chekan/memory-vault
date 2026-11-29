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
