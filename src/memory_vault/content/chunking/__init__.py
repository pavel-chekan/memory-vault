"""Pure content-chunking domain package."""

from memory_vault.content.chunking.errors import (
    ChunkingError,
    RetryableChunkingError,
    TerminalChunkingError,
)
from memory_vault.content.chunking.pages import (
    page_range_for_span,
    parse_pdf_page_spans,
)
from memory_vault.content.chunking.spec import (
    CHUNKING_SPECS,
    CURRENT_CHUNKING_SPEC,
    TOKENIZERS,
    ChunkingConfig,
    ChunkingSpec,
    build_strategy,
)
from memory_vault.content.chunking.strategy import (
    ChunkingStrategy,
    RecursiveChunkingStrategy,
)
from memory_vault.content.chunking.tokenizer import Tokenizer, WhitespaceTokenizer
from memory_vault.content.chunking.types import (
    Chunk,
    Heading,
    PageSpan,
    TokenSpan,
)

__all__ = [
    "CHUNKING_SPECS",
    "CURRENT_CHUNKING_SPEC",
    "TOKENIZERS",
    "Chunk",
    "ChunkingConfig",
    "ChunkingError",
    "ChunkingSpec",
    "ChunkingStrategy",
    "Heading",
    "PageSpan",
    "RecursiveChunkingStrategy",
    "RetryableChunkingError",
    "TerminalChunkingError",
    "TokenSpan",
    "Tokenizer",
    "WhitespaceTokenizer",
    "build_strategy",
    "page_range_for_span",
    "parse_pdf_page_spans",
]
