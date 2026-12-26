"""Import-hygiene tests for the web retrieval subsystem.

Heavy dependencies (httpx, httpcore, lxml) and ORM/service imports must stay
out of the light extraction import path and out of the web package's
transitive closure in the other direction. Each runtime check runs in a fresh
subprocess with the same ``PYTHONPATH`` pattern used by
``tests/content/extraction/test_protocol.py``.
"""

import os
import subprocess
import sys
from pathlib import Path

import memory_vault


def _run_script(script: str) -> subprocess.CompletedProcess[str]:
    module_file = memory_vault.__file__
    assert module_file is not None
    src_dir = str(Path(module_file).resolve().parents[1])

    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src_dir, existing)))

    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_extraction_package_import_loads_no_web_or_heavy_dependencies() -> None:
    script = (
        "import sys\n"
        "import memory_vault.content.extraction\n"
        "for name in (\n"
        "    'httpx',\n"
        "    'httpcore',\n"
        "    'lxml',\n"
        "    'memory_vault.content.extraction.web',\n"
        "):\n"
        "    assert name not in sys.modules, name\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr


def test_content_urls_import_loads_no_heavy_or_orm_dependencies() -> None:
    script = (
        "import sys\n"
        "import memory_vault.content.urls\n"
        "for name in (\n"
        "    'httpx',\n"
        "    'httpcore',\n"
        "    'lxml',\n"
        "    'sqlalchemy',\n"
        "    'memory_vault.models',\n"
        "    'memory_vault.services',\n"
        "    'memory_vault.content.extraction.web',\n"
        "):\n"
        "    assert name not in sys.modules, name\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr


def test_web_package_import_loads_no_orm_or_services() -> None:
    script = (
        "import sys\n"
        "import memory_vault.content.extraction.web\n"
        "assert 'sqlalchemy' not in sys.modules\n"
        "assert 'memory_vault.models' not in sys.modules\n"
        "assert 'memory_vault.services' not in sys.modules\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr


def test_services_content_extraction_wires_web_extractor() -> None:
    from memory_vault.content.extraction import ExtractorType
    from memory_vault.content.extraction.pdf import PdfExtractor
    from memory_vault.content.extraction.web import WebPageExtractor
    from memory_vault.models.knowledge_item import KnowledgeSourceType
    from memory_vault.services import content_extraction as services_module

    assert set(services_module._EXTRACTORS) == {
        KnowledgeSourceType.TELEGRAM_MESSAGE,
        KnowledgeSourceType.URL,
        KnowledgeSourceType.PDF,
    }
    assert set(services_module._INPUT_BUILDERS) == {
        KnowledgeSourceType.TELEGRAM_MESSAGE,
        KnowledgeSourceType.URL,
    }

    web_extractor = services_module._EXTRACTORS[KnowledgeSourceType.URL]

    assert isinstance(web_extractor, WebPageExtractor)
    assert web_extractor.extractor_type is ExtractorType.WEB_PAGE
    assert web_extractor.version == 1

    pdf_extractor = services_module._EXTRACTORS[KnowledgeSourceType.PDF]

    assert isinstance(pdf_extractor, PdfExtractor)
    assert pdf_extractor.extractor_type is ExtractorType.PDF
    assert pdf_extractor.version == 1
    assert KnowledgeSourceType.PDF not in services_module._INPUT_BUILDERS


def test_web_package_lazy_reexports_match_all() -> None:
    from memory_vault.content.extraction import web as web_package
    from memory_vault.content.extraction.web import FetchedPage, WebPageExtractor, validate_url

    assert FetchedPage is web_package.FetchedPage
    assert WebPageExtractor is web_package.WebPageExtractor
    assert validate_url is web_package.validate_url
    assert set(web_package.__all__) == {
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
    }

    namespace: dict[str, object] = {}
    exec("from memory_vault.content.extraction.web import *", namespace)
    for name in web_package.__all__:
        assert name in namespace, name
