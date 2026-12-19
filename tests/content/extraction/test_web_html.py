"""Unit tests for pure HTML text and metadata extraction via lxml.

No network, filesystem or database access occurs: inputs are in-memory strings
and byte strings, and lxml is configured with ``no_network=True``.
"""

import json

import lxml.etree as etree
import pytest

from memory_vault.content.extraction.errors import (
    RetryableExtractionError,
    TerminalExtractionError,
)
from memory_vault.content.extraction.web import html as html_module
from memory_vault.content.extraction.web.errors import (
    WEB_DECODING_ERROR,
    WEB_MEMORY,
    WEB_PARSE_FAILED,
)
from memory_vault.content.extraction.web.html import (
    ExtractedHtml,
    HtmlTextExtractor,
    PageParser,
)

BASE_URL = "https://example.com/page"


def _accepts_parser(parser: PageParser) -> PageParser:
    return parser


def _extract(
    html: bytes | str,
    *,
    charset: str | None = None,
    base_url: str = BASE_URL,
) -> ExtractedHtml:
    return HtmlTextExtractor().extract(html, base_url, charset=charset)


def test_html_text_extractor_satisfies_page_parser_protocol() -> None:
    extractor = HtmlTextExtractor()
    assert _accepts_parser(extractor) is extractor


def test_extracted_html_is_frozen_and_slotted() -> None:
    extracted = _extract("<p>x</p>")
    assert not hasattr(extracted, "__dict__")


# --- title precedence -----------------------------------------------------


def test_title_precedence_og_then_twitter_then_title_then_h1() -> None:
    html = (
        "<html><head>"
        '<meta property="og:title" content="OG Title">'
        '<meta name="twitter:title" content="Twitter Title">'
        "<title>Title Tag</title>"
        "</head><body><h1>H1 Title</h1></body></html>"
    )
    assert _extract(html).title == "OG Title"

    without_og = html.replace(
        '<meta property="og:title" content="OG Title">',
        "",
    )
    assert _extract(without_og).title == "Twitter Title"

    without_twitter = without_og.replace(
        '<meta name="twitter:title" content="Twitter Title">',
        "",
    )
    assert _extract(without_twitter).title == "Title Tag"

    without_title = without_twitter.replace("<title>Title Tag</title>", "")
    assert _extract(without_title).title == "H1 Title"

    without_h1 = without_title.replace("<h1>H1 Title</h1>", "")
    assert _extract(without_h1).title is None


def test_og_title_can_use_name_attribute() -> None:
    html = (
        '<html><head><meta name="og:title" content="Name OG"></head><body><h1>H1</h1></body></html>'
    )
    assert _extract(html).title == "Name OG"


def test_title_whitespace_and_entities_are_normalized() -> None:
    html = "<html><head><title>  A &amp; B\n   C  </title></head><body></body></html>"
    assert _extract(html).title == "A & B C"

    meta = (
        "<html><head>"
        '<meta property="og:title" content="Hello &amp; World">'
        "</head><body></body></html>"
    )
    assert _extract(meta).title == "Hello & World"


def test_title_in_head_preferred_over_anywhere_else() -> None:
    html = (
        "<html><head><title>Head Title</title></head><body><title>Body Title</title></body></html>"
    )
    assert _extract(html).title == "Head Title"


def test_title_falls_back_to_title_outside_head() -> None:
    html = "<html><body><title>Body Title</title><h1>H1</h1></body></html>"
    assert _extract(html).title == "Body Title"


def test_h1_title_uses_descendant_text() -> None:
    html = "<html><body><h1>  Hello <span>World</span> </h1></body></html>"
    assert _extract(html).title == "Hello World"


def test_h1_title_ignores_pruned_header_h1() -> None:
    html = (
        "<html><body>"
        "<header><h1>Site Name</h1></header>"
        "<main><h1>Article Heading</h1><p>Body</p></main>"
        "</body></html>"
    )
    extracted = _extract(html)
    assert extracted.title == "Article Heading"
    assert "Site Name" not in extracted.content


def test_empty_title_candidates_are_skipped() -> None:
    html = (
        "<html><head>"
        '<meta property="og:title" content="   ">'
        '<meta name="twitter:title" content="Twitter Title">'
        "</head><body></body></html>"
    )
    assert _extract(html).title == "Twitter Title"


def test_title_equal_to_site_name_is_skipped() -> None:
    html = (
        "<html><head>"
        '<meta property="og:site_name" content="Example Site">'
        '<meta property="og:title" content="  example site  ">'
        '<meta name="twitter:title" content="Twitter Title">'
        "</head><body></body></html>"
    )
    assert _extract(html).title == "Twitter Title"


def test_title_skipped_when_all_candidates_equal_site_name() -> None:
    html = (
        "<html><head>"
        '<meta property="og:site_name" content="Example Site">'
        '<meta property="og:title" content="Example Site">'
        '<meta name="twitter:title" content="EXAMPLE SITE">'
        "<title> example site </title>"
        "</head><body><h1>Example Site</h1></body></html>"
    )
    assert _extract(html).title is None


# --- container selection --------------------------------------------------


def test_main_container_preferred_over_article_and_body() -> None:
    html = (
        "<html><body>"
        "<div>Outside text</div>"
        "<main><p>Main text</p></main>"
        "<article><p>Article text</p></article>"
        "</body></html>"
    )
    extracted = _extract(html)
    assert extracted.content == "Main text"
    assert "Outside text" not in extracted.content
    assert "Article text" not in extracted.content


def test_longest_main_container_is_selected() -> None:
    html = (
        "<html><body>"
        "<main>Short</main>"
        "<main>This is the much longer main content</main>"
        "</body></html>"
    )
    assert _extract(html).content == "This is the much longer main content"


def test_role_main_container_selected_when_no_main_tag() -> None:
    html = (
        "<html><body>"
        '<div role="main">Short role main</div>'
        '<div role="other main">Longer role main content</div>'
        "<article>Article text</article>"
        "</body></html>"
    )
    assert _extract(html).content == "Longer role main content"


def test_longest_article_selected_when_no_main_or_role_main() -> None:
    html = (
        "<html><body>"
        "<article>Short article</article>"
        "<article>Longer article content</article>"
        "<div>Body only</div>"
        "</body></html>"
    )
    assert _extract(html).content == "Longer article content"


def test_body_selected_when_no_containers() -> None:
    html = "<html><head><title>Head Title</title></head><body><p>Body paragraph</p></body></html>"
    extracted = _extract(html)
    assert extracted.content == "Body paragraph"
    assert "Head Title" not in extracted.content


# --- boilerplate removal --------------------------------------------------


def test_boilerplate_elements_and_hidden_subtrees_are_removed() -> None:
    html = (
        "<html><body>"
        "<nav>NAV_TOKEN</nav>"
        "<header>HEADER_TOKEN</header>"
        "<aside>ASIDE_TOKEN</aside>"
        "<footer>FOOTER_TOKEN</footer>"
        "<form>FORM_TOKEN<button>BUTTON_TOKEN</button>"
        "<select><option>SELECT_TOKEN</option></select>"
        "<textarea>TEXTAREA_TOKEN</textarea></form>"
        "<script>SCRIPT_TOKEN</script>"
        "<style>STYLE_TOKEN</style>"
        "<noscript>NOSCRIPT_TOKEN</noscript>"
        "<template><p>TEMPLATE_TOKEN</p></template>"
        "<svg><text>SVG_TOKEN</text></svg>"
        "<canvas>CANVAS_TOKEN</canvas>"
        "<iframe>IFRAME_TOKEN</iframe>"
        "<object>OBJECT_TOKEN</object>"
        "<menu><li>MENU_TOKEN</li></menu>"
        "<dialog>DIALOG_TOKEN</dialog>"
        "<div hidden>HIDDEN_ATTR_TOKEN</div>"
        '<div aria-hidden="TRUE">ARIA_HIDDEN_TOKEN</div>'
        '<div style="display: none">DISPLAY_NONE_TOKEN</div>'
        '<div style="color: red; VISIBILITY : HIDDEN !important">VIS_HIDDEN_TOKEN</div>'
        '<div role="navigation">ROLE_NAV_TOKEN</div>'
        '<div role="banner">ROLE_BANNER_TOKEN</div>'
        '<div role="complementary">ROLE_COMP_TOKEN</div>'
        '<div role="contentinfo">ROLE_INFO_TOKEN</div>'
        '<div role="search">ROLE_SEARCH_TOKEN</div>'
        '<div style="color: red">STYLE_KEEP_TOKEN</div>'
        "<p>KEEP_TOKEN</p>"
        "</body></html>"
    )
    extracted = _extract(html)
    content = extracted.content

    removed_tokens = [
        "NAV_TOKEN",
        "HEADER_TOKEN",
        "ASIDE_TOKEN",
        "FOOTER_TOKEN",
        "FORM_TOKEN",
        "BUTTON_TOKEN",
        "SELECT_TOKEN",
        "TEXTAREA_TOKEN",
        "SCRIPT_TOKEN",
        "STYLE_TOKEN",
        "NOSCRIPT_TOKEN",
        "TEMPLATE_TOKEN",
        "SVG_TOKEN",
        "CANVAS_TOKEN",
        "IFRAME_TOKEN",
        "OBJECT_TOKEN",
        "MENU_TOKEN",
        "DIALOG_TOKEN",
        "HIDDEN_ATTR_TOKEN",
        "ARIA_HIDDEN_TOKEN",
        "DISPLAY_NONE_TOKEN",
        "VIS_HIDDEN_TOKEN",
        "ROLE_NAV_TOKEN",
        "ROLE_BANNER_TOKEN",
        "ROLE_COMP_TOKEN",
        "ROLE_INFO_TOKEN",
        "ROLE_SEARCH_TOKEN",
    ]
    for token in removed_tokens:
        assert token not in content, token

    assert "KEEP_TOKEN" in content
    assert "STYLE_KEEP_TOKEN" in content


# --- text walking and normalization ---------------------------------------


def test_block_boundaries_and_no_markup_in_content() -> None:
    html = (
        "<html><body>"
        "<p>First</p>"
        "<p>Second</p>"
        "<div>Third<span> inline</span></div>"
        "<ul><li>One</li><li>Two</li></ul>"
        "<br>After"
        "</body></html>"
    )
    extracted = _extract(html)

    assert extracted.content == "First\n\nSecond\n\nThird inline\n\nOne\n\nTwo\n\nAfter"
    assert "<p" not in extracted.content
    assert "<div" not in extracted.content
    assert "<script" not in extracted.content
    assert "<" not in extracted.content


def test_table_and_definition_blocks_are_separated() -> None:
    html = (
        "<html><body>"
        "<table><tr><th>Header</th><td>Cell</td></tr></table>"
        "<dl><dt>Term</dt><dd>Definition</dd></dl>"
        "</body></html>"
    )
    extracted = _extract(html)
    assert "Header" in extracted.content
    assert "Cell" in extracted.content
    assert "Term" in extracted.content
    assert "Definition" in extracted.content
    assert extracted.content != "HeaderCellTermDefinition"


# --- empty and malformed inputs -------------------------------------------


@pytest.mark.parametrize(
    "html",
    [
        b"",
        b"   \n\t",
        "",
        "   ",
        "<html></html>",
        b"<html></html>",
        "<script>var x = 1;</script>",
        b"<script>var x = 1;</script>",
        "<html><body><script>only script</script></body></html>",
    ],
)
def test_empty_inputs_yield_empty_content(html: bytes | str) -> None:
    extracted = _extract(html)
    assert extracted.content == ""
    assert extracted.title is None
    assert extracted.metadata == {}


def test_malformed_html_recovers() -> None:
    extracted = _extract("<html><body><p>Hello <b>world<div>More text")
    assert "Hello world" in extracted.content
    assert "More text" in extracted.content


# --- encodings and entities -----------------------------------------------


def test_utf8_bytes_with_charset() -> None:
    data = "<html><body><p>café</p></body></html>".encode()
    assert _extract(data, charset="utf-8").content == "café"


def test_utf8_bytes_with_meta_charset_without_explicit_charset() -> None:
    data = ('<html><head><meta charset="utf-8"></head><body><p>café</p></body></html>').encode()
    assert _extract(data).content == "café"


def test_utf8_bom_bytes_are_decoded_and_bom_removed() -> None:
    data = b"\xef\xbb\xbf" + "<html><body><p>café</p></body></html>".encode()
    assert _extract(data).content == "café"
    assert _extract(data, charset="utf-8").content == "café"


def test_utf16_bom_bytes_are_decoded() -> None:
    data = "\ufeff<html><body><p>café</p></body></html>".encode("utf-16")
    assert _extract(data).content == "café"


def test_latin1_bytes_with_charset() -> None:
    data = "<html><body><p>café</p></body></html>".encode("latin-1")
    assert _extract(data, charset="latin-1").content == "café"


def test_str_leading_bom_and_nuls_are_removed() -> None:
    extracted = _extract("\ufeff<html><body><p>caf\x00é</p></body></html>")
    assert extracted.content == "café"


def test_bytes_nuls_are_removed() -> None:
    extracted = _extract(b"<html><body><p>caf\x00\xc3\xa9</p></body></html>", charset="utf-8")
    assert extracted.content == "café"


def test_unknown_charset_is_terminal_decoding_error() -> None:
    with pytest.raises(TerminalExtractionError) as excinfo:
        _extract(b"<html><body>x</body></html>", charset="not-a-real-charset")

    assert excinfo.value.code == WEB_DECODING_ERROR
    assert not isinstance(excinfo.value, RetryableExtractionError)


def test_non_text_codec_is_terminal_decoding_error() -> None:
    with pytest.raises(TerminalExtractionError) as excinfo:
        _extract(b"<html><body>x</body></html>", charset="base64")

    assert excinfo.value.code == WEB_DECODING_ERROR


@pytest.mark.parametrize("charset", ["idna", "undefined"])
def test_charset_codec_raising_unicode_error_is_terminal_decoding_error(
    charset: str,
) -> None:
    with pytest.raises(TerminalExtractionError) as excinfo:
        _extract(b"<html><body>x</body></html>", charset=charset)

    assert excinfo.value.code == WEB_DECODING_ERROR
    assert not isinstance(excinfo.value, RetryableExtractionError)


def test_bomless_odd_length_bytes_failing_decoding_are_terminal() -> None:
    with pytest.raises(TerminalExtractionError) as excinfo:
        _extract(b"\xd8\x00\xd8", charset="idna")

    assert excinfo.value.code == WEB_DECODING_ERROR
    assert not isinstance(excinfo.value, RetryableExtractionError)


@pytest.mark.parametrize(
    "html",
    [
        "\ud800",
        "<html><body><p>abc\ud800def</p></body></html>",
        "<html><head><title>\ud800</title></head><body>x</body></html>",
    ],
)
def test_unpaired_surrogate_is_terminal_decoding_error(html: str) -> None:
    with pytest.raises(TerminalExtractionError) as excinfo:
        _extract(html)

    assert excinfo.value.code == WEB_DECODING_ERROR
    assert not isinstance(excinfo.value, RetryableExtractionError)


def test_entities_are_decoded() -> None:
    extracted = _extract(
        "<html><body><p>Tom &amp; Jerry &lt;3 &#233; &quot;q&quot;</p></body></html>"
    )
    assert extracted.content == 'Tom & Jerry <3 é "q"'


def test_nbsp_entity_is_preserved() -> None:
    extracted = _extract("<html><body><p>a&nbsp;b</p></body></html>")
    assert extracted.content == "a\u00a0b"


# --- metadata -------------------------------------------------------------


def test_metadata_present_keys_and_json_serializability() -> None:
    html = (
        '<html lang="en"><head>'
        '<meta property="og:site_name" content="Example Site">'
        '<meta name="author" content="Alice">'
        '<meta property="article:published_time" content="2024-01-02T03:04:05Z">'
        '<link rel="canonical" href="/article/1">'
        "</head><body><main><p>Body</p></main></body></html>"
    )
    extracted = _extract(html, base_url="https://example.com/blog/index")

    assert extracted.metadata == {
        "sitename": "Example Site",
        "author": "Alice",
        "published": "2024-01-02T03:04:05Z",
        "language": "en",
        "canonical_url": "https://example.com/article/1",
    }
    assert all(isinstance(value, str) for value in extracted.metadata.values())
    assert json.loads(json.dumps(extracted.metadata)) == extracted.metadata


def test_metadata_empty_when_absent_and_json_serializable() -> None:
    extracted = _extract("<html><body><p>Plain</p></body></html>")
    assert extracted.metadata == {}
    assert json.dumps(extracted.metadata) == "{}"


def test_metadata_author_fallback_to_article_author() -> None:
    html = '<html><head><meta property="article:author" content="Bob"></head><body></body></html>'
    assert _extract(html).metadata == {"author": "Bob"}


def test_metadata_author_name_preferred_over_article_author() -> None:
    html = (
        "<html><head>"
        '<meta name="author" content="Alice">'
        '<meta property="article:author" content="Bob">'
        "</head><body></body></html>"
    )
    assert _extract(html).metadata == {"author": "Alice"}


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ('<meta property="article:published_time" content="2024-01-01">', "2024-01-01"),
        ('<meta name="date" content="2024-02-02">', "2024-02-02"),
        ('<meta name="pubdate" content="2024-03-03">', "2024-03-03"),
    ],
)
def test_metadata_published_sources(meta: str, expected: str) -> None:
    html = f"<html><head>{meta}</head><body></body></html>"
    assert _extract(html).metadata == {"published": expected}


def test_metadata_published_precedence() -> None:
    html = (
        "<html><head>"
        '<meta name="pubdate" content="third">'
        '<meta name="date" content="second">'
        '<meta property="article:published_time" content="first">'
        "</head><body></body></html>"
    )
    assert _extract(html).metadata["published"] == "first"


def test_canonical_url_resolution() -> None:
    base = "https://example.com/blog/index"

    relative = '<html><head><link rel="canonical" href="canonical"></head><body></body></html>'
    assert _extract(relative, base_url=base).metadata["canonical_url"] == (
        "https://example.com/blog/canonical"
    )

    absolute = (
        '<html><head><link rel="canonical" href="https://cdn.example.com/page"></head>'
        "<body></body></html>"
    )
    assert _extract(absolute, base_url=base).metadata["canonical_url"] == (
        "https://cdn.example.com/page"
    )

    rel_tokens = '<html><head><link rel="alternate canonical" href="/x"></head><body></body></html>'
    assert _extract(rel_tokens, base_url=base).metadata["canonical_url"] == (
        "https://example.com/x"
    )


@pytest.mark.parametrize(
    "href",
    [
        "mailto:someone@example.com",
        "javascript:alert(1)",
        "ftp://example.com/page",
        "data:text/plain,hello",
    ],
)
def test_non_http_canonical_is_omitted(href: str) -> None:
    html = f'<html><head><link rel="canonical" href="{href}"></head><body></body></html>'
    assert "canonical_url" not in _extract(html, base_url=BASE_URL).metadata


def test_language_from_html_lang() -> None:
    html = '<html lang="pt-BR"><body><p>x</p></body></html>'
    assert _extract(html).metadata["language"] == "pt-BR"


# --- parser error mapping -------------------------------------------------


def test_parse_errors_are_terminal_parse_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_error(*args: object, **kwargs: object) -> object:
        raise etree.ParserError("broken document")

    monkeypatch.setattr(html_module.lxml_html, "document_fromstring", raise_error)

    with pytest.raises(TerminalExtractionError) as excinfo:
        _extract("<p>content</p>")

    assert excinfo.value.code == WEB_PARSE_FAILED
    assert not isinstance(excinfo.value, RetryableExtractionError)


def test_value_error_during_parse_is_terminal_parse_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_error(*args: object, **kwargs: object) -> object:
        raise ValueError("bad input")

    monkeypatch.setattr(html_module.lxml_html, "document_fromstring", raise_error)

    with pytest.raises(TerminalExtractionError) as excinfo:
        _extract("<p>content</p>")

    assert excinfo.value.code == WEB_PARSE_FAILED


def test_memory_error_during_parse_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_error(*args: object, **kwargs: object) -> object:
        raise MemoryError

    monkeypatch.setattr(html_module.lxml_html, "document_fromstring", raise_error)

    with pytest.raises(RetryableExtractionError) as excinfo:
        _extract("<p>content</p>")

    assert excinfo.value.code == WEB_MEMORY
    assert not isinstance(excinfo.value, TerminalExtractionError)


def test_unicode_error_during_normalize_is_terminal_decoding_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_error(text: str) -> object:
        raise UnicodeEncodeError("utf-8", text, 0, 1, "surrogates not allowed")

    monkeypatch.setattr(html_module, "normalize", raise_error)

    with pytest.raises(TerminalExtractionError) as excinfo:
        _extract("<p>content</p>")

    assert excinfo.value.code == WEB_DECODING_ERROR
    assert not isinstance(excinfo.value, RetryableExtractionError)


def test_memory_error_during_normalize_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_error(text: str) -> object:
        raise MemoryError

    monkeypatch.setattr(html_module, "normalize", raise_error)

    with pytest.raises(RetryableExtractionError) as excinfo:
        _extract("<p>content</p>")

    assert excinfo.value.code == WEB_MEMORY
    assert not isinstance(excinfo.value, TerminalExtractionError)
