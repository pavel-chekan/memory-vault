"""Deterministic local embedding provider for tests/dev."""

import hashlib
from collections.abc import Sequence

from memory_vault.content.embeddings.protocol import EmbeddingPurpose
from memory_vault.content.embeddings.spec import (
    DEFAULT_EMBEDDING_SPEC,
    EmbeddingSpec,
)


class DeterministicEmbeddingProvider:
    def __init__(self, spec: EmbeddingSpec = DEFAULT_EMBEDDING_SPEC) -> None:
        self._spec = spec

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    async def embed(
        self,
        texts: Sequence[str],
        *,
        purpose: EmbeddingPurpose = EmbeddingPurpose.DOCUMENT,
    ) -> Sequence[Sequence[object]]:
        del purpose
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        dimensions = self._spec.dimensions
        seed = (f"{self._spec.model}\x00{self._spec.dimensions}\x00{text}").encode()
        values: list[float] = []
        counter = 0
        while len(values) < dimensions:
            digest = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
            for byte in digest:
                values.append(byte / 127.5 - 1.0)
                if len(values) == dimensions:
                    break
            counter += 1
        return values
