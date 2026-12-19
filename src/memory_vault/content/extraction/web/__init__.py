"""Web-page source retrieval and text extraction helpers.

This package is intentionally not imported by
``memory_vault.content.extraction``: it is an explicitly imported subsystem,
not part of the light import path. Import submodules such as
``memory_vault.content.extraction.web.urls`` where web support is needed.

The package root re-exports the URL, DNS, transport, fetch, HTML and extractor
APIs so callers can import them from ``memory_vault.content.extraction.web``.
Re-exports are resolved lazily so importing submodules such as ``web.errors``
or ``web.dns`` does not eagerly load ``httpx`` or ``lxml``.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from memory_vault.content.extraction.web.dns import Resolver, SystemResolver
    from memory_vault.content.extraction.web.extractor import WebPageExtractor
    from memory_vault.content.extraction.web.fetcher import (
        FetchedPage,
        PageFetcher,
        WebPageFetcher,
    )
    from memory_vault.content.extraction.web.html import (
        ExtractedHtml,
        HtmlTextExtractor,
        PageParser,
    )
    from memory_vault.content.extraction.web.transport import (
        PinnedAsyncHTTPTransport,
        PinnedNetworkBackend,
    )
    from memory_vault.content.extraction.web.urls import (
        ValidatedUrl,
        validate_addresses,
        validate_url,
    )

__all__ = [
    "ExtractedHtml",
    "FetchedPage",
    "HtmlTextExtractor",
    "PageFetcher",
    "PageParser",
    "PinnedAsyncHTTPTransport",
    "PinnedNetworkBackend",
    "Resolver",
    "SystemResolver",
    "ValidatedUrl",
    "WebPageExtractor",
    "WebPageFetcher",
    "validate_addresses",
    "validate_url",
]

_LAZY_MODULES: dict[str, tuple[str, ...]] = {
    "memory_vault.content.extraction.web.dns": ("Resolver", "SystemResolver"),
    "memory_vault.content.extraction.web.extractor": ("WebPageExtractor",),
    "memory_vault.content.extraction.web.fetcher": (
        "FetchedPage",
        "PageFetcher",
        "WebPageFetcher",
    ),
    "memory_vault.content.extraction.web.html": (
        "ExtractedHtml",
        "HtmlTextExtractor",
        "PageParser",
    ),
    "memory_vault.content.extraction.web.transport": (
        "PinnedAsyncHTTPTransport",
        "PinnedNetworkBackend",
    ),
    "memory_vault.content.extraction.web.urls": (
        "ValidatedUrl",
        "validate_addresses",
        "validate_url",
    ),
}
_LAZY_EXPORTS: dict[str, str] = {
    name: module_name for module_name, names in _LAZY_MODULES.items() for name in names
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
