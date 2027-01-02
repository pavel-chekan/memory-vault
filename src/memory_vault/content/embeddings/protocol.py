"""Provider-independent embedding contract."""

from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol, runtime_checkable

from memory_vault.content.embeddings.spec import EmbeddingSpec


class EmbeddingPurpose(StrEnum):
    DOCUMENT = "document"
    QUERY = "query"


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def spec(self) -> EmbeddingSpec: ...

    async def embed(
        self,
        texts: Sequence[str],
        *,
        purpose: EmbeddingPurpose = EmbeddingPurpose.DOCUMENT,
    ) -> Sequence[Sequence[object]]: ...
