"""Scripted embedding provider fake for tests."""

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from memory_vault.content.embeddings import (
    DEFAULT_EMBEDDING_SPEC,
    DeterministicEmbeddingProvider,
    EmbeddingPurpose,
    EmbeddingSpec,
)


@dataclass(frozen=True, slots=True)
class EmbeddingCall:
    texts: list[str]
    purpose: EmbeddingPurpose


ResponseItem = (
    BaseException
    | Sequence[Sequence[object]]
    | Callable[[EmbeddingCall], Sequence[Sequence[object]]]
)


class FakeEmbeddingProvider:
    """Deterministic provider with scripted failures and call recording."""

    def __init__(
        self,
        spec: EmbeddingSpec = DEFAULT_EMBEDDING_SPEC,
        *,
        responses: Sequence[ResponseItem] | None = None,
        delay: float = 0.0,
        on_embed: Callable[[], Awaitable[None] | None] | None = None,
    ) -> None:
        self._spec = spec
        self._responses: list[ResponseItem] = list(responses or [])
        self._delay = delay
        self._on_embed = on_embed
        self._fallback = DeterministicEmbeddingProvider(spec)
        self.calls: list[EmbeddingCall] = []
        self.active_calls = 0
        self.max_active_calls = 0

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    async def embed(
        self,
        texts: Sequence[str],
        *,
        purpose: EmbeddingPurpose = EmbeddingPurpose.DOCUMENT,
    ) -> Sequence[Sequence[object]]:
        call = EmbeddingCall(texts=list(texts), purpose=purpose)
        self.calls.append(call)
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            if self._delay > 0:
                import asyncio

                await asyncio.sleep(self._delay)
            if self._on_embed is not None:
                hook = self._on_embed()
                if inspect.isawaitable(hook):
                    await hook
            if self._responses:
                response = self._responses.pop(0)
                if isinstance(response, BaseException):
                    raise response
                if callable(response):
                    return response(call)
                return response
            return [self._fallback._vector(text) for text in texts]
        finally:
            self.active_calls -= 1


def vector_fill(value: float, dimensions: int) -> list[float]:
    return [value] * dimensions


def valid_vectors(count: int, dimensions: int, *, value: float = 0.1) -> list[list[float]]:
    return [[value + index / 100.0] * dimensions for index in range(count)]


def unused(_: Any = None) -> None:
    return None
