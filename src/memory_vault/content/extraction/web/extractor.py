"""Web page content extractor: fetch, parse off the event loop, merge metadata.

``WebPageExtractor`` implements ``ContentExtractor[WebPageInput]``. Fetching is
delegated to a ``PageFetcher`` and synchronous HTML parsing to a ``PageParser``
run in a worker thread under its own timeout. Metadata merges parser metadata
with fetch facts (final URL, status, content type and optional charset); page
facts win on key collision. Empty parsed content yields an
``EmptyExtractionResult`` with reason ``NO_TEXT_LAYER``.

Errors from the fetcher and parser propagate unchanged, except a parse timeout
which maps to the terminal ``WEB_PARSE_TIMEOUT``. Cancellation is never caught.
"""

import asyncio
from typing import ClassVar, Final

from memory_vault.content.extraction.errors import TerminalExtractionError
from memory_vault.content.extraction.types import (
    EmptyExtractionResult,
    ExtractionResult,
    ExtractorType,
    WebPageInput,
)
from memory_vault.content.extraction.web.errors import NO_TEXT_LAYER, WEB_PARSE_TIMEOUT
from memory_vault.content.extraction.web.fetcher import PageFetcher, WebPageFetcher
from memory_vault.content.extraction.web.html import HtmlTextExtractor, PageParser

PARSE_TIMEOUT_SECONDS: Final[float] = 20.0


class WebPageExtractor:
    """Fetch a web page and extract normalized text, title and metadata."""

    extractor_type: ClassVar[ExtractorType] = ExtractorType.WEB_PAGE
    version: ClassVar[int] = 1

    def __init__(
        self,
        *,
        fetcher: PageFetcher | None = None,
        parser: PageParser | None = None,
        parse_timeout: float = PARSE_TIMEOUT_SECONDS,
    ) -> None:
        self._fetcher: PageFetcher = fetcher if fetcher is not None else WebPageFetcher()
        self._parser: PageParser = parser if parser is not None else HtmlTextExtractor()
        self._parse_timeout = parse_timeout

    async def extract(self, source: WebPageInput) -> ExtractionResult | EmptyExtractionResult:
        """Fetch ``source.url``, parse its body off the loop and build a result."""
        page = await self._fetcher.fetch(source.url)

        try:
            async with asyncio.timeout(self._parse_timeout):
                extracted = await asyncio.to_thread(
                    self._parser.extract,
                    page.body,
                    page.final_url,
                    charset=page.charset,
                )
        except TimeoutError as exc:
            raise TerminalExtractionError(
                WEB_PARSE_TIMEOUT,
                f"HTML parsing exceeded {self._parse_timeout} seconds",
            ) from exc

        metadata: dict[str, object] = {
            **extracted.metadata,
            "final_url": page.final_url,
            "status_code": page.status_code,
            "content_type": page.content_type,
        }
        if page.charset is not None:
            metadata["charset"] = page.charset

        if not extracted.content:
            return EmptyExtractionResult(reason=NO_TEXT_LAYER, metadata=metadata)

        return ExtractionResult(
            content=extracted.content,
            title=extracted.title,
            metadata=metadata,
        )
