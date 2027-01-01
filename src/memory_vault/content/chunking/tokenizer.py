"""Replaceable tokenization abstraction and default whitespace tokenizer."""

import re
from typing import ClassVar, Protocol, runtime_checkable

from memory_vault.content.chunking.types import TokenSpan


@runtime_checkable
class Tokenizer(Protocol):
    name: ClassVar[str]
    version: ClassVar[int]

    def count(self, text: str) -> int: ...

    def token_spans(self, text: str) -> tuple[TokenSpan, ...]: ...


class WhitespaceTokenizer:
    """Whitespace-delimited tokenizer: tokens are Unicode ``\\S+`` runs."""

    name: ClassVar[str] = "whitespace"
    version: ClassVar[int] = 1

    _token_re = re.compile(r"\S+")

    def token_spans(self, text: str) -> tuple[TokenSpan, ...]:
        return tuple(
            TokenSpan(start=match.start(), end=match.end())
            for match in self._token_re.finditer(text)
        )

    def count(self, text: str) -> int:
        return len(self.token_spans(text))
