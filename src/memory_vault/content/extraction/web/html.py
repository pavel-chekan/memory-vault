"""Pure HTML-to-text and metadata extraction via lxml.

``HtmlTextExtractor`` is synchronous and performs no I/O. It decodes bytes when
a charset is supplied (or a BOM is present), parses with network access
disabled, prunes boilerplate elements and hidden subtrees, selects the main
content container, and returns normalized plain text plus a handful of
string metadata values. No lxml objects ever leave this module.

Parsing failures map to ``WEB_PARSE_FAILED``; an unknown charset maps to
``WEB_DECODING_ERROR``; ``MemoryError`` maps to the retryable ``WEB_MEMORY``.
"""

import codecs
import re
from dataclasses import dataclass
from typing import Final, Protocol
from urllib.parse import urljoin, urlsplit

import lxml.etree as etree
import lxml.html as lxml_html

from memory_vault.content.extraction.errors import (
    RetryableExtractionError,
    TerminalExtractionError,
)
from memory_vault.content.extraction.web.errors import (
    WEB_DECODING_ERROR,
    WEB_MEMORY,
    WEB_PARSE_FAILED,
)
from memory_vault.content.normalizer import normalize

_PRUNED_TAGS: Final[frozenset[str]] = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "canvas",
        "iframe",
        "object",
        "embed",
        "form",
        "input",
        "button",
        "select",
        "textarea",
        "nav",
        "header",
        "footer",
        "aside",
        "menu",
        "dialog",
    }
)
_PRUNED_ROLES: Final[frozenset[str]] = frozenset(
    {"navigation", "banner", "complementary", "contentinfo", "search"}
)
_BLOCK_TAGS: Final[frozenset[str]] = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "tr",
        "td",
        "th",
        "pre",
        "blockquote",
        "br",
        "hr",
        "dd",
        "dt",
        "figcaption",
        "main",
        "table",
    }
)
_WHITESPACE_RE = re.compile(r"\s+")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


@dataclass(frozen=True, slots=True)
class ExtractedHtml:
    """Plain extraction output: normalized text, title and string metadata."""

    content: str
    title: str | None
    metadata: dict[str, object]


class PageParser(Protocol):
    """Synchronous HTML parser contract."""

    def extract(
        self,
        html: bytes | str,
        base_url: str,
        *,
        charset: str | None = None,
    ) -> ExtractedHtml: ...


def _clean_value(value: str) -> str:
    """Collapse internal whitespace and trim surrounding whitespace."""
    return _WHITESPACE_RE.sub(" ", value).strip()


def _decode_bytes(data: bytes, charset: str) -> str:
    try:
        codecs.lookup(charset)
        text = data.decode(charset, errors="replace")
    except (LookupError, UnicodeError, ValueError) as exc:
        raise TerminalExtractionError(
            WEB_DECODING_ERROR,
            f"Charset could not be used to decode the document: {charset}",
        ) from exc
    text = text.replace("\x00", "")
    if text.startswith("\ufeff"):
        text = text[1:]
    return text


def _reject_unpaired_surrogates(text: str) -> None:
    if _SURROGATE_RE.search(text):
        raise TerminalExtractionError(
            WEB_DECODING_ERROR,
            "Input contains unpaired surrogate code points",
        )


def _prepare_input(html: bytes | str, charset: str | None) -> bytes | str:
    if isinstance(html, str):
        text = html.replace("\x00", "")
        if text.startswith("\ufeff"):
            text = text[1:]
        return text

    if charset is not None:
        return _decode_bytes(html, charset)

    if html.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = html.decode("utf-16", errors="replace")
        text = text.replace("\x00", "")
        if text.startswith("\ufeff"):
            text = text[1:]
        return text
    if html.startswith(b"\xef\xbb\xbf"):
        text = html.decode("utf-8-sig", errors="replace")
        text = text.replace("\x00", "")
        if text.startswith("\ufeff"):
            text = text[1:]
        return text
    return html.replace(b"\x00", b"")


def _hidden_by_style(style: str) -> bool:
    compact = re.sub(r"\s+", "", style).lower()
    for declaration in compact.split(";"):
        name, sep, value = declaration.partition(":")
        if not sep:
            continue
        value = value.split("!", 1)[0]
        if name == "display" and value == "none":
            return True
        if name == "visibility" and value == "hidden":
            return True
    return False


def _should_prune(element: etree._Element, tag: str) -> bool:
    if tag in _PRUNED_TAGS:
        return True
    if element.get("hidden") is not None:
        return True
    aria_hidden = element.get("aria-hidden")
    if aria_hidden is not None and aria_hidden.strip().lower() == "true":
        return True
    role = element.get("role")
    if role is not None:
        tokens = role.strip().lower().split()
        if any(token in _PRUNED_ROLES for token in tokens):
            return True
    style = element.get("style")
    return style is not None and _hidden_by_style(style)


def _prune(document: etree._Element) -> None:
    elements = list(document.iter())
    for element in reversed(elements):
        tag = element.tag
        if not isinstance(tag, str):
            continue
        if element is document or not _should_prune(element, tag.lower()):
            continue
        if element.getparent() is not None:
            element.drop_tree()


def _text_length(element: etree._Element) -> int:
    return sum(len(part) for part in element.itertext())


def _select_container(document: etree._Element) -> etree._Element:
    mains: list[etree._Element] = []
    role_mains: list[etree._Element] = []
    articles: list[etree._Element] = []
    body: etree._Element | None = None

    for element in document.iter():
        tag = element.tag
        if not isinstance(tag, str):
            continue
        lowered = tag.lower()
        if lowered == "main":
            mains.append(element)
        elif lowered == "article":
            articles.append(element)
        elif lowered == "body" and body is None:
            body = element
        role = element.get("role")
        if role is not None and "main" in role.strip().lower().split():
            role_mains.append(element)

    if mains:
        return max(mains, key=_text_length)
    if role_mains:
        return max(role_mains, key=_text_length)
    if articles:
        return max(articles, key=_text_length)
    if body is not None:
        return body
    return document


def _collect_text(container: etree._Element) -> str:
    parts: list[str] = []
    for event, element in etree.iterwalk(container, events=("start", "end")):
        tag = element.tag
        if not isinstance(tag, str):
            continue
        is_block = tag.lower() in _BLOCK_TAGS
        if event == "start":
            if is_block:
                parts.append("\n")
            if element.text:
                parts.append(element.text)
        else:
            if is_block:
                parts.append("\n")
            if element is not container and element.tail:
                parts.append(element.tail)
    return "".join(parts)


def _element_text(element: etree._Element) -> str:
    return "".join(element.itertext())


def _iter_meta(document: etree._Element) -> list[etree._Element]:
    return [
        element
        for element in document.iter()
        if isinstance(element.tag, str) and element.tag.lower() == "meta"
    ]


def _meta_content(
    metas: list[etree._Element],
    candidates: tuple[tuple[str, str], ...],
) -> str | None:
    for attribute, expected in candidates:
        for meta in metas:
            actual = meta.get(attribute)
            if actual is None or actual.strip().lower() != expected:
                continue
            content = meta.get("content")
            if content is not None:
                cleaned = _clean_value(content)
                if cleaned:
                    return cleaned
    return None


def _find_title_tag(document: etree._Element) -> str | None:
    titles = [
        element
        for element in document.iter()
        if isinstance(element.tag, str) and element.tag.lower() == "title"
    ]
    for title in titles:
        for ancestor in title.iterancestors():
            if isinstance(ancestor.tag, str) and ancestor.tag.lower() == "head":
                return _element_text(title)
    if titles:
        return _element_text(titles[0])
    return None


def _find_first_h1(document: etree._Element) -> str | None:
    for element in document.iter():
        if isinstance(element.tag, str) and element.tag.lower() == "h1":
            return _element_text(element)
    return None


def _extract_metadata(document: etree._Element, base_url: str) -> dict[str, object]:
    metas = _iter_meta(document)
    metadata: dict[str, object] = {}

    sitename = _meta_content(
        metas,
        (("property", "og:site_name"), ("name", "og:site_name")),
    )
    if sitename is not None:
        metadata["sitename"] = sitename

    author = _meta_content(
        metas,
        (("name", "author"), ("property", "article:author")),
    )
    if author is not None:
        metadata["author"] = author

    published = _meta_content(
        metas,
        (
            ("property", "article:published_time"),
            ("name", "article:published_time"),
            ("name", "date"),
            ("name", "pubdate"),
        ),
    )
    if published is not None:
        metadata["published"] = published

    html_element: etree._Element | None = None
    if isinstance(document.tag, str) and document.tag.lower() == "html":
        html_element = document
    else:
        for element in document.iter():
            if isinstance(element.tag, str) and element.tag.lower() == "html":
                html_element = element
                break
    if html_element is not None:
        lang = html_element.get("lang")
        if lang is not None:
            cleaned_lang = _clean_value(lang)
            if cleaned_lang:
                metadata["language"] = cleaned_lang

    canonical_url = _find_canonical(document, base_url)
    if canonical_url is not None:
        metadata["canonical_url"] = canonical_url

    return metadata


def _find_canonical(document: etree._Element, base_url: str) -> str | None:
    for element in document.iter():
        tag = element.tag
        if not isinstance(tag, str) or tag.lower() != "link":
            continue
        rel = element.get("rel")
        if rel is None or "canonical" not in rel.strip().lower().split():
            continue
        href = element.get("href")
        if not isinstance(href, str) or not href.strip():
            continue
        try:
            resolved: str = urljoin(base_url, href.strip())
            scheme = urlsplit(resolved).scheme.lower()
        except ValueError:
            return None
        if scheme in ("http", "https"):
            return resolved
        return None
    return None


def _extract_title(
    document: etree._Element,
    metas: list[etree._Element],
    site_name: str | None,
) -> str | None:
    raw_candidates: list[str | None] = [
        _meta_content(metas, (("property", "og:title"), ("name", "og:title"))),
        _meta_content(metas, (("property", "twitter:title"), ("name", "twitter:title"))),
        _find_title_tag(document),
        _find_first_h1(document),
    ]

    for raw_candidate in raw_candidates:
        if raw_candidate is None:
            continue
        candidate = _clean_value(raw_candidate)
        if not candidate:
            continue
        if site_name is not None and candidate.casefold() == site_name.casefold():
            continue
        return candidate
    return None


class HtmlTextExtractor:
    """Parse HTML into normalized plain text, title and string metadata."""

    def extract(
        self,
        html: bytes | str,
        base_url: str,
        *,
        charset: str | None = None,
    ) -> ExtractedHtml:
        try:
            prepared = _prepare_input(html, charset)
            if isinstance(prepared, str):
                _reject_unpaired_surrogates(prepared)

            if isinstance(prepared, bytes):
                if not prepared.strip():
                    return ExtractedHtml(content="", title=None, metadata={})
            elif not prepared.strip():
                return ExtractedHtml(content="", title=None, metadata={})

            parser = lxml_html.HTMLParser(
                recover=True,
                no_network=True,
                huge_tree=False,
                remove_comments=True,
                remove_pis=True,
                collect_ids=False,
            )
            try:
                document = lxml_html.document_fromstring(prepared, parser=parser)
            except MemoryError as exc:
                raise RetryableExtractionError(
                    WEB_MEMORY,
                    "Out of memory while parsing HTML",
                ) from exc
            except (
                etree.ParserError,
                etree.XMLSyntaxError,
                ValueError,
                UnicodeError,
                LookupError,
            ) as exc:
                raise TerminalExtractionError(
                    WEB_PARSE_FAILED,
                    "HTML could not be parsed",
                ) from exc

            _prune(document)
            container = _select_container(document)
            content = normalize(_collect_text(container)).content
            metadata = _extract_metadata(document, base_url)
            site_name = metadata.get("sitename")
            title = _extract_title(
                document,
                _iter_meta(document),
                site_name if isinstance(site_name, str) else None,
            )
            return ExtractedHtml(content=content, title=title, metadata=metadata)
        except MemoryError as exc:
            raise RetryableExtractionError(
                WEB_MEMORY,
                "Out of memory while extracting HTML",
            ) from exc
        except (UnicodeError, ValueError) as exc:
            raise TerminalExtractionError(
                WEB_DECODING_ERROR,
                "HTML could not be decoded or normalized",
            ) from exc
