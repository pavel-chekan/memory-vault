"""Import-hygiene checks for the pure content embeddings package."""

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


def test_embeddings_package_import_loads_no_orm_storage_or_http() -> None:
    script = (
        "import sys\n"
        "import memory_vault.content.embeddings\n"
        "import memory_vault.content.embeddings.spec\n"
        "import memory_vault.content.embeddings.errors\n"
        "import memory_vault.content.embeddings.config\n"
        "import memory_vault.content.embeddings.protocol\n"
        "import memory_vault.content.embeddings.validation\n"
        "import memory_vault.content.embeddings.instructions\n"
        "import memory_vault.content.embeddings.query\n"
        "import memory_vault.content.embeddings.deterministic\n"
        "for name in (\n"
        "    'sqlalchemy',\n"
        "    'memory_vault.models',\n"
        "    'memory_vault.services',\n"
        "    'memory_vault.storage',\n"
        "    'aiogram',\n"
        "    'botocore',\n"
        "    'aiobotocore',\n"
        "    'httpx',\n"
        "):\n"
        "    assert name not in sys.modules, name\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr


def test_services_content_embedding_imports_no_storage_or_aiogram() -> None:
    script = (
        "import sys\n"
        "import memory_vault.services.content_embedding\n"
        "for name in (\n"
        "    'memory_vault.storage',\n"
        "    'memory_vault.storage.s3',\n"
        "    'aiogram',\n"
        "    'aiobotocore',\n"
        "    'botocore',\n"
        "):\n"
        "    assert name not in sys.modules, name\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr


def test_embedding_workers_import_no_aiogram() -> None:
    script = (
        "import sys\n"
        "import memory_vault.workers.embedding_requested\n"
        "import memory_vault.workers.embeddings_completed\n"
        "for name in ('aiogram', 'memory_vault.storage.s3', 'aiobotocore'):\n"
        "    assert name not in sys.modules, name\n"
    )
    completed = _run_script(script)
    assert completed.returncode == 0, completed.stderr
