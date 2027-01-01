"""Chunking configuration, versioned specs and strategy registries."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from memory_vault.content.chunking.errors import TerminalChunkingError
from memory_vault.content.chunking.tokenizer import Tokenizer, WhitespaceTokenizer

SPEC_UNSUPPORTED = "CHUNKING_SPEC_UNSUPPORTED"

if TYPE_CHECKING:
    from memory_vault.content.chunking.strategy import ChunkingStrategy


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    target_tokens: int = 400
    max_tokens: int = 600
    overlap_tokens: int = 50

    def __post_init__(self) -> None:
        if self.target_tokens <= 0:
            raise ValueError("target_tokens must be greater than zero")
        if self.max_tokens < self.target_tokens:
            raise ValueError("max_tokens must be at least target_tokens")
        if self.overlap_tokens < 0 or self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens must satisfy 0 <= overlap < target_tokens")


@dataclass(frozen=True, slots=True)
class ChunkingSpec:
    strategy_name: str = "recursive"
    strategy_version: int = 1
    tokenizer_name: str = "whitespace"
    tokenizer_version: int = 1
    config: ChunkingConfig = ChunkingConfig()

    @property
    def config_hash(self) -> str:
        identity = {
            "strategy_name": self.strategy_name,
            "strategy_version": self.strategy_version,
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_version": self.tokenizer_version,
            "target_tokens": self.config.target_tokens,
            "max_tokens": self.config.max_tokens,
            "overlap_tokens": self.config.overlap_tokens,
        }
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


CURRENT_CHUNKING_SPEC = ChunkingSpec()

# Released specs/tokenizers are kept forever: in-flight outbox events may
# reference any previously released (name, version) pair. Never remove them.
CHUNKING_SPECS: Mapping[tuple[str, int], ChunkingSpec] = {
    ("recursive", 1): CURRENT_CHUNKING_SPEC,
}
TOKENIZERS: Mapping[tuple[str, int], Tokenizer] = {
    ("whitespace", 1): WhitespaceTokenizer(),
}


def build_strategy(spec: ChunkingSpec) -> ChunkingStrategy:
    """Resolve a strategy for ``spec``; unknown specs raise terminal error."""
    key = (spec.strategy_name, spec.strategy_version)
    if key not in CHUNKING_SPECS:
        raise TerminalChunkingError(
            SPEC_UNSUPPORTED,
            f"unsupported chunking strategy {spec.strategy_name!r} version {spec.strategy_version}",
        )
    tokenizer = TOKENIZERS.get((spec.tokenizer_name, spec.tokenizer_version))
    if tokenizer is None:
        raise TerminalChunkingError(
            SPEC_UNSUPPORTED,
            f"unsupported tokenizer {spec.tokenizer_name!r} version {spec.tokenizer_version}",
        )
    # Import lazily to avoid a module import cycle.
    from memory_vault.content.chunking.strategy import RecursiveChunkingStrategy

    if spec.strategy_name == "recursive":
        return RecursiveChunkingStrategy(
            name=spec.strategy_name,
            version=spec.strategy_version,
            config=spec.config,
            tokenizer=tokenizer,
        )
    raise TerminalChunkingError(
        SPEC_UNSUPPORTED,
        f"unsupported chunking strategy {spec.strategy_name!r}",
    )
