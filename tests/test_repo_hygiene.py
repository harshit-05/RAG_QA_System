"""ISS-09 as a test: build artifacts, indexes and media never get tracked again.

``.gitignore`` (S0-1) only keeps *untracked* files out; a ``git add -f`` or a file
committed before an ignore rule existed stays tracked, which is exactly how ISS-09
happened. So the guard reads what git actually tracks. It runs in the suite, not
as a shell step in ``ci.yml``, so it also runs locally and has a negative control.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import REPO_ROOT

#: What ISS-09 had committed, by kind: bytecode, the FAISS index, a screen
#: recording, an editor backup, and parquet data no loader reads. The corpus PDFs
#: are tracked on purpose (a fresh clone must be able to ingest, S0-6).
#: ``vectorstore/`` is anchored at the root, where v0.3's ``paths.vector_store`` put the
#: index: a source *package* of that name must not count as an artifact. An index
#: elsewhere is still caught by its ``.faiss`` / ``.pkl`` extension. ``var/``, also at the
#: root, is ``paths.state`` since S3-2: the writer lock, and from S3-8 the job records
#: and the hashed keys file, none of which belongs in the repository. ``backups/`` is
#: ``paths.backups`` since S3-10: snapshots of the index, with the corpus's text.
ARTIFACT = re.compile(
    r"(^|/)__pycache__/"
    r"|^vectorstore/"
    r"|^var/"
    r"|^backups/"
    r"|^caddy-data/"
    r"|\.(pyc|faiss|pkl|parquet|webm|mp4|mkv|save)$"
)


def tracked_artifacts(repo: Path) -> list[str]:
    """Every path git tracks in ``repo`` that matches :data:`ARTIFACT`."""
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True, timeout=30
    ).stdout.decode()
    return [path for path in listed.split("\0") if path and ARTIFACT.search(path)]


@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="not a git checkout")
def test_no_build_artifacts_index_or_media_are_tracked() -> None:
    assert tracked_artifacts(REPO_ROOT) == []


@pytest.mark.parametrize(
    ("path", "artifact"),
    [
        ("vectorstore/db_faiss/index.faiss", True),
        ("vectorstore/db_faiss/index.pkl", True),
        ("src/rag_qa/__pycache__/chain.cpython-312.pyc", True),
        ("corpus/train.parquet", True),
        ("Screencast from 30-07-25 04_25_00 PM IST.webm", True),
        ("v1/docx_processor.py.save", True),
        # Lookalikes that must stay allowed:
        ("src/rag_qa/vectorstore.py", False),  # the module, not the index folder
        # ...and if Phase 3's store swap makes that module a package:
        ("src/rag_qa/vectorstore/__init__.py", False),
        ("src/rag_qa/vectorstore/qdrant.py", False),
        ("indexes/elsewhere/index.faiss", True),  # an index anywhere is still caught, by extension
        ("corpus/2412.14140v2.pdf", False),  # corpus PDFs are tracked on purpose
        ("var/ingest.lock", True),  # paths.state (S3-2)
        ("backups/rag_qa/20261229T120000000000Z-x.snapshot", True),  # paths.backups (S3-10)
        ("caddy-data/caddy/pki/authorities/local/root.key", True),  # the runbook's copy
        ("src/rag_qa/backup.py", False),
        ("src/rag_qa/var/state.py", False),  # a package of that name is not the folder
        ("tests/test_registry.py", False),
    ],
)
def test_the_pattern_flags_iss09s_files_and_not_their_lookalikes(path: str, artifact: bool) -> None:
    assert bool(ARTIFACT.search(path)) is artifact


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_negative_control_a_force_added_index_is_caught(tmp_path: Path) -> None:
    # The ISS-09 path: .gitignore would have stopped a plain `git add`, but not -f.
    # A scratch repository of the test's own, never the real one.
    (tmp_path / ".gitignore").write_text("vectorstore/\n")
    (tmp_path / "vectorstore" / "db_faiss").mkdir(parents=True)
    (tmp_path / "vectorstore" / "db_faiss" / "index.faiss").write_bytes(b"\x00")
    (tmp_path / "vectorstore.py").write_text("")
    git = ["git", "-c", "init.defaultBranch=main"]
    subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True, timeout=30)
    subprocess.run([*git, "add", "-f", "."], cwd=tmp_path, check=True, timeout=30)

    assert tracked_artifacts(tmp_path) == ["vectorstore/db_faiss/index.faiss"]


# --- .env holds secrets; .env.example holds names (S3-6, DEC-21) -----------------------------


@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="not a git checkout")
def test_dot_env_is_ignored_and_its_example_is_not() -> None:
    # The hosted fallback's key may sit in .env (the shell loads it); the repository is
    # public, so git must never take it in by a plain `git add`.
    ignored = subprocess.run(
        ["git", "check-ignore", "--quiet", ".env"], cwd=REPO_ROOT, check=False, timeout=30
    )
    assert ignored.returncode == 0, ".env is not gitignored"
    example = subprocess.run(
        ["git", "check-ignore", "--quiet", ".env.example"], cwd=REPO_ROOT, check=False, timeout=30
    )
    assert example.returncode == 1, ".env.example must be tracked, so it is not ignored"


def test_the_env_example_names_variables_and_holds_no_value() -> None:
    lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    settings = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    assert settings, ".env.example names nothing"
    for line in settings:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*=", line), f"a value, or not NAME=, in: {line!r}"
    assert "RAG_FALLBACK_API_KEY=" in settings
