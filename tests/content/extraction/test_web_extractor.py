"""Unit tests for the web page extractor orchestration.

Fakes replace the fetcher and parser; no network, DNS, threads beyond
``asyncio.to_thread`` or HTML parsing occur.
"""

import asyncio
import json
import threading
import time

import pytest

from memory_vault.content.extraction import (
    ContentExtractor,
    EmptyExtractionResult,
    ExtractionResult,
    ExtractorType,
    RetryableExtractionError,
    TerminalExtractionError,
    WebPageInput,
)
from memory_vault.content.extraction.web.errors import NO_TEXT_LAYER, WEB_PARSE_TIMEOUT
from memory_vault.content.extraction.web.extractor import (
    PARSE_TIMEOUT_SECONDS,
    WebPageExtractor,
)
from memory_vault.content.extraction.web.fetcher import FetchedPage
from memory_vault.content.extraction.web.html import ExtractedHtml

URL = "https://example.com/start"
FINAL_URL = "https://example.com/final"
BODY = b"<html><body><p>Hello</p></body></html>"


def _accepts_web_extractor(
    extractor: ContentExtractor[WebPageInput],
) -> ContentExtractor[WebPageInput]:
    return extractor


class FakeFetcher:
    def __init__(
        self,
        page: FetchedPage | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.page = page
        self.error = error
        self.urls: list[str] = []

    async def fetch(self, url: str) -> FetchedPage:
        self.urls.append(url)
        if self.error is not None:
            raise self.error
        assert self.page is not None
        return self.page


class FakeParser:
    def __init__(
        self,
        result: ExtractedHtml | None = None,
        *,
        error: Exception | None = None,
        sleep_seconds: float = 0.0,
    ) -> None:
        self.result = result
        self.error = error
        self.sleep_seconds = sleep_seconds
        self.calls: list[tuple[bytes | str, str, str | None]] = []
        self.thread_ids: list[int] = []

    def extract(
        self,
        html: bytes | str,
        base_url: str,
        *,
        charset: str | None = None,
    ) -> ExtractedHtml:
        self.calls.append((html, base_url, charset))
        self.thread_ids.append(threading.get_ident())
        if self.sleep_seconds:
            time.sleep(self.sleep_seconds)
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


class SlowFetcher:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def fetch(self, url: str) -> FetchedPage:
        self.started.set()
        await asyncio.sleep(10)
        return FetchedPage(
            final_url=url,
            status_code=200,
            content_type="text/html",
            charset=None,
            body=b"",
        )


def _page(
    *,
    charset: str | None = "utf-8",
    body: bytes = BODY,
    status_code: int = 200,
    content_type: str = "text/html",
) -> FetchedPage:
    return FetchedPage(
        final_url=FINAL_URL,
        status_code=status_code,
        content_type=content_type,
        charset=charset,
        body=body,
    )


# --- invariants -----------------------------------------------------------


def test_default_parse_timeout_constant() -> None:
    assert PARSE_TIMEOUT_SECONDS == 20.0


def test_web_page_extractor_satisfies_content_extractor_protocol() -> None:
    extractor = WebPageExtractor()
    assert _accepts_web_extractor(extractor) is extractor
    assert isinstance(extractor, ContentExtractor)
    assert extractor.extractor_type is ExtractorType.WEB_PAGE
    assert extractor.version == 1


# --- success paths --------------------------------------------------------


async def test_success_merges_metadata_and_forwards_fields() -> None:
    fetcher = FakeFetcher(_page())
    parser = FakeParser(
        ExtractedHtml(
            content="Hello",
            title="Title",
            metadata={"author": "Alice", "status_code": 999},
        )
    )
    extractor = WebPageExtractor(fetcher=fetcher, parser=parser)

    result = await extractor.extract(WebPageInput(url=URL))

    assert isinstance(result, ExtractionResult)
    assert result.content == "Hello"
    assert result.title == "Title"
    assert result.metadata == {
        "author": "Alice",
        "final_url": FINAL_URL,
        "status_code": 200,
        "content_type": "text/html",
        "charset": "utf-8",
    }
    assert fetcher.urls == [URL]
    assert parser.calls == [(BODY, FINAL_URL, "utf-8")]
    assert json.loads(json.dumps(result.metadata)) == result.metadata


async def test_charset_none_is_omitted_from_metadata() -> None:
    fetcher = FakeFetcher(_page(charset=None))
    parser = FakeParser(ExtractedHtml(content="Hello", title=None, metadata={}))
    extractor = WebPageExtractor(fetcher=fetcher, parser=parser)

    result = await extractor.extract(WebPageInput(url=URL))

    assert isinstance(result, ExtractionResult)
    assert result.metadata == {
        "final_url": FINAL_URL,
        "status_code": 200,
        "content_type": "text/html",
    }
    assert parser.calls == [(BODY, FINAL_URL, None)]
    assert json.loads(json.dumps(result.metadata)) == result.metadata


async def test_empty_content_returns_empty_extraction_result() -> None:
    fetcher = FakeFetcher(_page())
    parser = FakeParser(ExtractedHtml(content="", title="Ignored", metadata={"author": "Alice"}))
    extractor = WebPageExtractor(fetcher=fetcher, parser=parser)

    result = await extractor.extract(WebPageInput(url=URL))

    assert isinstance(result, EmptyExtractionResult)
    assert result.reason == NO_TEXT_LAYER
    assert result.metadata == {
        "author": "Alice",
        "final_url": FINAL_URL,
        "status_code": 200,
        "content_type": "text/html",
        "charset": "utf-8",
    }
    assert json.loads(json.dumps(result.metadata)) == result.metadata


async def test_parser_runs_off_the_event_loop_thread() -> None:
    loop_thread = threading.get_ident()
    fetcher = FakeFetcher(_page())
    parser = FakeParser(ExtractedHtml(content="Hello", title=None, metadata={}))
    extractor = WebPageExtractor(fetcher=fetcher, parser=parser)

    await extractor.extract(WebPageInput(url=URL))

    assert parser.thread_ids
    assert all(thread_id != loop_thread for thread_id in parser.thread_ids)


# --- failure paths --------------------------------------------------------


async def test_parse_timeout_maps_to_terminal_error() -> None:
    fetcher = FakeFetcher(_page())
    parser = FakeParser(
        ExtractedHtml(content="Hello", title=None, metadata={}),
        sleep_seconds=0.05,
    )
    extractor = WebPageExtractor(
        fetcher=fetcher,
        parser=parser,
        parse_timeout=0.001,
    )

    with pytest.raises(TerminalExtractionError) as excinfo:
        await extractor.extract(WebPageInput(url=URL))

    assert excinfo.value.code == WEB_PARSE_TIMEOUT
    assert not isinstance(excinfo.value, RetryableExtractionError)


@pytest.mark.parametrize(
    "error",
    [
        TerminalExtractionError("WEB_TEST_TERMINAL", "terminal"),
        RetryableExtractionError("WEB_TEST_RETRYABLE", "retryable"),
    ],
)
async def test_fetcher_extraction_error_propagates_unchanged(error: Exception) -> None:
    fetcher = FakeFetcher(error=error)
    parser = FakeParser(ExtractedHtml(content="Hello", title=None, metadata={}))
    extractor = WebPageExtractor(fetcher=fetcher, parser=parser)

    with pytest.raises(type(error)) as excinfo:
        await extractor.extract(WebPageInput(url=URL))

    assert excinfo.value is error
    assert parser.calls == []


async def test_parser_extraction_error_propagates_unchanged() -> None:
    error = TerminalExtractionError("WEB_PARSE_FAILED", "broken")
    fetcher = FakeFetcher(_page())
    parser = FakeParser(error=error)
    extractor = WebPageExtractor(fetcher=fetcher, parser=parser)

    with pytest.raises(TerminalExtractionError) as excinfo:
        await extractor.extract(WebPageInput(url=URL))

    assert excinfo.value is error


async def test_cancellation_propagates() -> None:
    fetcher = SlowFetcher()
    parser = FakeParser(ExtractedHtml(content="Hello", title=None, metadata={}))
    extractor = WebPageExtractor(fetcher=fetcher, parser=parser)

    task = asyncio.create_task(extractor.extract(WebPageInput(url=URL)))
    await fetcher.started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert parser.calls == []
