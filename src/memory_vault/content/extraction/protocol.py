"""Content extractor contract (protocol).

A ``ContentExtractor`` declares an ``extractor_type`` (kind of source it
handles), a ``version`` (class attribute, incremented when the extraction
pipeline changes) and an ``extract`` coroutine taking a contravariant source
input and returning ``ExtractionResult | EmptyExtractionResult``.

The protocol is generic over ``InputT`` so the same contract applies to
text, web page and PDF sources without duplicating the shape.
"""

from typing import ClassVar, Protocol, TypeVar, runtime_checkable

from memory_vault.content.extraction.types import (
    EmptyExtractionResult,
    ExtractionResult,
    ExtractorType,
)

InputT = TypeVar("InputT", contravariant=True)


@runtime_checkable
class ContentExtractor(Protocol[InputT]):
    """Contract every extraction implementation must satisfy."""

    extractor_type: ClassVar[ExtractorType]
    version: ClassVar[int]

    async def extract(self, source: InputT) -> ExtractionResult | EmptyExtractionResult: ...
