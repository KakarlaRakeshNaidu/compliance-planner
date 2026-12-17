from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / ".git").exists(), reason="a downloaded copy has no git repository"
)


@pytest.fixture
def scratch_index(tmp_path: Path) -> dict[str, str]:
    objects = tmp_path / "objects"
    objects.mkdir()
    git_objects = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-path", "objects"],
        cwd=ROOT,
        text=True,
    ).strip()
    return {
        **os.environ,
        "GIT_INDEX_FILE": str(tmp_path / "index"),
        "GIT_OBJECT_DIRECTORY": str(objects),
        "GIT_ALTERNATE_OBJECT_DIRECTORIES": git_objects,
    }


@pytest.mark.parametrize(
    ("name", "content", "allowed"),
    [
        ("nested/.env", "test only", False),
        (".env.local", "test only", False),
        (".env.example", "GROQ_API_KEY=\n", True),
        ("notes", "desk-lamp task-list", True),
        ("notes", "past-risk-and-return-verification-agency", True),
        ("notes", "gsk_" + "a" * 40, False),
        ("notes", "KEY=sk-" + "a" * 24, False),
        ("example/.env.example", "AIza" + "a" * 35, False),
    ],
)
def test_secret_check_reads_staged_blob(
    scratch_index: dict[str, str], name: str, content: str, allowed: bool
) -> None:
    oid = subprocess.check_output(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=ROOT,
        env=scratch_index,
        input=content,
        text=True,
    ).strip()
    subprocess.run(
        ["git", "update-index", "--add", "--cacheinfo", "100644", oid, name],
        cwd=ROOT,
        env=scratch_index,
        check=True,
    )
    result = subprocess.run(
        ["bash", "scripts/check_secrets.sh"],
        cwd=ROOT,
        env=scratch_index,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (0 if allowed else 1)
    assert content not in result.stdout + result.stderr
