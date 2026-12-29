"""The suite itself: no test can reach the live index (S3-10, caveat 43).

A probe outside the ``qdrant`` fixture once published fake points over this host's live alias.
Inside the suite, these hold the two guards ``conftest.py`` adds behind that fixture.
"""

import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from conftest import CLOSED_URL, COLLECTION, REAL_CONFIG, REPO_ROOT, live_server_problem


def test_a_store_built_outside_the_fixture_s_patch_reaches_nothing() -> None:
    # A child process has no patch, as caveat 43's probe had none. It inherits the test's
    # environment, so the real config's store fails to connect.
    child = (
        "import sys; from rag_qa.components import build_store; "
        "from rag_qa.config import load_config; "
        "store = build_store(load_config(sys.argv[1])); print(store.url); store.check()"
    )
    ran = subprocess.run(
        [sys.executable, "-c", child, str(REAL_CONFIG)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert ran.stdout.strip() == CLOSED_URL
    assert ran.returncode != 0 and "Is Qdrant running?" in ran.stderr


@pytest.mark.qdrant_server
def test_the_server_tests_are_exempt_from_the_closed_port() -> None:
    # It overrides a store's own url, client or not, and the snapshot calls connect afresh.
    assert "RAG_QDRANT_URL" not in os.environ


@contextmanager
def answering(status: int, body: Any) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def aliases(*names: str) -> dict[str, Any]:
    return {"result": {"aliases": [{"alias_name": n, "collection_name": "c"} for n in names]}}


@pytest.mark.parametrize(
    ("status", "body", "problem"),
    [
        (401, {}, "it requires a key"),
        (200, aliases("ci", COLLECTION), f"it holds the alias {COLLECTION!r}"),
        (200, aliases("ci"), None),  # CI's service container, after its ingest
        (200, aliases(), None),
        (200, ["not Qdrant"], None),
        (500, {}, None),
    ],
)
def test_a_live_server_is_told_from_a_throwaway(status: int, body: Any, problem: str) -> None:
    with answering(status, body) as url:
        assert live_server_problem(url) == problem


def test_a_server_that_does_not_answer_is_left_to_the_tests() -> None:
    assert live_server_problem(CLOSED_URL) is None


def test_a_run_against_a_live_server_stops_before_any_test() -> None:
    with answering(200, aliases(COLLECTION)) as url:
        ran = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "tests/test_sparse.py",
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "RAG_TEST_QDRANT_URL": url},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert ran.returncode == pytest.ExitCode.USAGE_ERROR
    assert "is not a throwaway Qdrant" in ran.stdout + ran.stderr
    assert "passed" not in ran.stdout
