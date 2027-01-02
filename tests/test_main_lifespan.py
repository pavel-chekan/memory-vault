import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

import memory_vault.main as main_module
from memory_vault.config import Settings
from memory_vault.main import lifespan
from memory_vault.storage.errors import StorageConfigurationError
from memory_vault.storage.protocol import ObjectStorage


class _FakeEngine:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def dispose(self) -> None:
        self.events.append("engine_disposed")


class _FakeSession:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def close(self) -> None:
        self.events.append("bot_closed")


class _FakeBot:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.session = _FakeSession(events)


class _FakeDispatcher:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self._stop = asyncio.Event()

    async def start_polling(self, bot: Any, **kwargs: Any) -> None:
        self.events.append("polling_started")
        await self._stop.wait()

    async def stop_polling(self) -> None:
        self.events.append("polling_stopped")
        self._stop.set()


class _FakeStorage:
    def __init__(self, events: list[str], *, fail_ensure: bool) -> None:
        self.events = events
        self.fail_ensure = fail_ensure

    async def ensure_bucket(self) -> None:
        self.events.append("ensure_bucket")
        if self.fail_ensure:
            raise StorageConfigurationError("bucket forbidden")

    async def __aenter__(self) -> _FakeStorage:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class _FakeStorageContext:
    def __init__(self, storage: _FakeStorage, events: list[str]) -> None:
        self._storage = storage
        self._events = events

    async def __aenter__(self) -> ObjectStorage:
        self._events.append("storage_entered")
        return self._storage  # type: ignore[return-value]

    async def __aexit__(self, *args: Any) -> None:
        self._events.append("storage_exited")


class _FakeWorker:
    def __init__(
        self,
        session_factory: Any,
        handlers: Any,
        **kwargs: Any,
    ) -> None:
        self.events = _EVENTS
        self._stop = asyncio.Event()
        self.started = False
        self.handlers = handlers
        self.events.append("worker_created")

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        self.events.append("worker_stopped")
        self._stop.set()

    async def wait_for_stop(self) -> None:
        await self._stop.wait()

    async def run(self) -> None:
        self.events.append("worker_started")
        await self._stop.wait()


_EVENTS: list[str] = []


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "postgres_password": SecretStr("secret"),
        "telegram_bot_token": SecretStr("token"),
        "storage_access_key": SecretStr("access"),
        "storage_secret_key": SecretStr("secret"),
        "outbox_worker_enabled": True,
        "storage_ensure_bucket": True,
        "outbox_shutdown_timeout_seconds": 1.0,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _make_file(path: Path) -> None:
    path.write_text("not a directory")


def _is_dir(path: Path) -> bool:
    return path.is_dir()


def _patch_lifespan(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    settings: Settings,
    *,
    fail_ensure: bool = False,
    handlers_captured: list[dict[str, Any]] | None = None,
) -> None:
    global _EVENTS
    _EVENTS = events
    storage = _FakeStorage(events, fail_ensure=fail_ensure)

    monkeypatch.setattr(main_module, "get_settings", lambda: settings)
    monkeypatch.setattr(
        main_module,
        "create_async_engine",
        lambda *args, **kwargs: _FakeEngine(events),
    )
    monkeypatch.setattr(
        main_module,
        "async_sessionmaker",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        main_module,
        "Bot",
        lambda token: events.append("bot_created") or _FakeBot(events),
    )
    monkeypatch.setattr(
        main_module,
        "create_dispatcher",
        lambda session_factory: events.append("dispatcher_created") or _FakeDispatcher(events),
    )
    monkeypatch.setattr(
        main_module,
        "create_object_storage",
        lambda settings: _FakeStorageContext(storage, events),
    )

    def record_handlers(session_factory: Any, **kwargs: Any) -> dict[str, Any]:
        events.append("handlers_created")
        if handlers_captured is not None:
            handlers_captured.append(kwargs)
        return {}

    monkeypatch.setattr(main_module, "create_outbox_handlers", record_handlers)
    monkeypatch.setattr(main_module, "OutboxWorker", _FakeWorker)


def _assert_ordered(events: list[str], *expected: str) -> None:
    indices = [events.index(event) for event in expected]
    assert indices == sorted(indices), events


async def test_lifespan_starts_storage_worker_and_shuts_down_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _patch_lifespan(monkeypatch, events, _settings())
    app = SimpleNamespace(state=SimpleNamespace())

    async with lifespan(app):  # type: ignore[arg-type]
        for _ in range(5):
            await asyncio.sleep(0)
        assert "storage_entered" in events
        assert "worker_created" in events

    _assert_ordered(
        events,
        "bot_created",
        "dispatcher_created",
        "storage_entered",
        "ensure_bucket",
        "handlers_created",
        "worker_created",
        "polling_started",
        "worker_started",
        "worker_stopped",
        "polling_stopped",
        "bot_closed",
        "storage_exited",
        "engine_disposed",
    )


async def test_lifespan_startup_failure_cleans_up_created_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _patch_lifespan(monkeypatch, events, _settings(), fail_ensure=True)
    app = SimpleNamespace(state=SimpleNamespace())

    with pytest.raises(StorageConfigurationError):
        async with lifespan(app):  # type: ignore[arg-type]
            raise AssertionError("lifespan must not yield after ensure_bucket failure")

    _assert_ordered(
        events,
        "bot_created",
        "dispatcher_created",
        "storage_entered",
        "ensure_bucket",
        "bot_closed",
        "storage_exited",
        "engine_disposed",
    )
    assert "handlers_created" not in events
    assert "worker_created" not in events
    assert "polling_started" not in events


async def test_lifespan_skips_ensure_bucket_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _patch_lifespan(
        monkeypatch,
        events,
        _settings(outbox_worker_enabled=True, storage_ensure_bucket=False),
    )
    app = SimpleNamespace(state=SimpleNamespace())

    async with lifespan(app):  # type: ignore[arg-type]
        await asyncio.sleep(0)

    assert "storage_entered" in events
    assert "storage_exited" in events
    assert "ensure_bucket" not in events
    assert "worker_created" in events


async def test_lifespan_without_worker_does_not_open_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _patch_lifespan(monkeypatch, events, _settings(outbox_worker_enabled=False))
    app = SimpleNamespace(state=SimpleNamespace())

    async with lifespan(app):  # type: ignore[arg-type]
        for _ in range(5):
            await asyncio.sleep(0)

    _assert_ordered(
        events,
        "bot_created",
        "dispatcher_created",
        "polling_started",
        "polling_stopped",
        "bot_closed",
        "engine_disposed",
    )
    assert "storage_entered" not in events
    assert "handlers_created" not in events
    assert "worker_created" not in events


async def test_lifespan_validates_and_creates_storage_temp_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    captured: list[dict[str, Any]] = []
    temp_dir = tmp_path / "nested" / "work"
    _patch_lifespan(
        monkeypatch,
        events,
        _settings(storage_temp_dir=temp_dir),
        handlers_captured=captured,
    )
    app = SimpleNamespace(state=SimpleNamespace())

    async with lifespan(app):  # type: ignore[arg-type]
        await asyncio.sleep(0)
        assert _is_dir(temp_dir)
        assert captured[0]["temp_dir"] == temp_dir


async def test_lifespan_fails_cleanly_when_storage_temp_dir_unusable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    bad_path = tmp_path / "not-a-dir"
    _make_file(bad_path)
    _patch_lifespan(monkeypatch, events, _settings(storage_temp_dir=bad_path))
    app = SimpleNamespace(state=SimpleNamespace())

    with pytest.raises(StorageConfigurationError, match="storage_temp_dir"):
        async with lifespan(app):  # type: ignore[arg-type]
            raise AssertionError("lifespan must not yield with unusable temp dir")

    assert "storage_entered" not in events
    assert "handlers_created" not in events
    assert "worker_created" not in events
    _assert_ordered(events, "bot_created", "dispatcher_created", "bot_closed", "engine_disposed")


async def test_prepare_storage_temp_dir_write_probe_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def failing_mkstemp(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("denied")

    monkeypatch.setattr(main_module.tempfile, "mkstemp", failing_mkstemp)

    with pytest.raises(StorageConfigurationError, match="PermissionError"):
        main_module._prepare_storage_temp_dir(tmp_path)


def test_prepare_storage_temp_dir_accepts_none() -> None:
    assert main_module._prepare_storage_temp_dir(None) is None


async def test_lifespan_passes_embedding_runtime_to_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    captured: list[dict[str, Any]] = []
    provider = SimpleNamespace(spec=SimpleNamespace())
    config = SimpleNamespace()
    calls: list[Settings] = []

    def fake_runtime(settings: Settings) -> tuple[Any, Any]:
        events.append("embedding_runtime_built")
        calls.append(settings)
        return provider, config

    _patch_lifespan(
        monkeypatch,
        events,
        _settings(),
        handlers_captured=captured,
    )
    monkeypatch.setattr(main_module, "build_embedding_runtime", fake_runtime)
    app = SimpleNamespace(state=SimpleNamespace())

    async with lifespan(app):  # type: ignore[arg-type]
        await asyncio.sleep(0)

    assert len(calls) == 1
    assert captured[0]["embedding_provider"] is provider
    assert captured[0]["embedding_config"] is config
    _assert_ordered(
        events,
        "storage_entered",
        "ensure_bucket",
        "embedding_runtime_built",
        "handlers_created",
        "worker_created",
    )


async def test_lifespan_embedding_config_error_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from memory_vault.content.embeddings import EmbeddingConfigurationError

    events: list[str] = []
    _patch_lifespan(monkeypatch, events, _settings())

    def failing_runtime(settings: Settings) -> tuple[Any, Any]:
        events.append("embedding_runtime_failed")
        raise EmbeddingConfigurationError("bad embedding settings")

    monkeypatch.setattr(main_module, "build_embedding_runtime", failing_runtime)
    app = SimpleNamespace(state=SimpleNamespace())

    with pytest.raises(EmbeddingConfigurationError, match="bad embedding settings"):
        async with lifespan(app):  # type: ignore[arg-type]
            raise AssertionError("lifespan must not yield after embedding config failure")

    _assert_ordered(
        events,
        "bot_created",
        "dispatcher_created",
        "storage_entered",
        "ensure_bucket",
        "embedding_runtime_failed",
        "bot_closed",
        "storage_exited",
        "engine_disposed",
    )
    assert "handlers_created" not in events
    assert "worker_created" not in events


async def test_lifespan_without_worker_does_not_build_embedding_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    called = False

    def fake_runtime(settings: Settings) -> tuple[Any, Any]:
        nonlocal called
        called = True
        return SimpleNamespace(), SimpleNamespace()

    _patch_lifespan(
        monkeypatch,
        events,
        _settings(outbox_worker_enabled=False),
    )
    monkeypatch.setattr(main_module, "build_embedding_runtime", fake_runtime)
    app = SimpleNamespace(state=SimpleNamespace())

    async with lifespan(app):  # type: ignore[arg-type]
        await asyncio.sleep(0)

    assert called is False
    assert "handlers_created" not in events
