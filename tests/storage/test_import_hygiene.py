"""Import-hygiene checks for the storage subsystem boundaries."""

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


def test_storage_package_imports_no_cloud_client() -> None:
    script = (
        "import sys\n"
        "import memory_vault.storage\n"
        "import memory_vault.storage.protocol\n"
        "import memory_vault.storage.keys\n"
        "for name in ('aiobotocore', 'botocore', 'memory_vault.storage.s3'):\n"
        "    assert name not in sys.modules, name\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr


def test_content_extraction_imports_no_storage_or_orm_or_cloud_client() -> None:
    script = (
        "import sys\n"
        "import memory_vault.content.extraction\n"
        "import memory_vault.content.extraction.types\n"
        "import memory_vault.content.extraction.pdf\n"
        "for name in (\n"
        "    'memory_vault.storage',\n"
        "    'memory_vault.storage.s3',\n"
        "    'aiobotocore',\n"
        "    'botocore',\n"
        "    'sqlalchemy',\n"
        "    'memory_vault.models',\n"
        "):\n"
        "    assert name not in sys.modules, name\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr


def test_services_content_extraction_does_not_load_concrete_s3_adapter() -> None:
    script = (
        "import sys\n"
        "import memory_vault.services.content_extraction\n"
        "for name in (\n"
        "    'memory_vault.storage.s3',\n"
        "    'aiobotocore',\n"
        "    'botocore',\n"
        "):\n"
        "    assert name not in sys.modules, name\n"
        "assert 'memory_vault.storage.protocol' in sys.modules\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr


def test_workers_source_file_received_does_not_import_aiogram_or_s3_adapter() -> None:
    script = (
        "import sys\n"
        "import memory_vault.workers.source_file_received\n"
        "for name in (\n"
        "    'aiogram',\n"
        "    'memory_vault.bot',\n"
        "    'memory_vault.storage.s3',\n"
        "    'aiobotocore',\n"
        "    'botocore',\n"
        "):\n"
        "    assert name not in sys.modules, name\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr


def test_services_telegram_download_does_not_import_aiogram() -> None:
    script = (
        "import sys\n"
        "import memory_vault.services.telegram_download\n"
        "assert 'aiogram' not in sys.modules\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr
