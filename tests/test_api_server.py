"""``rag-serve`` (S2-7, DEC-18): what it refuses before it starts, and how it starts.

uvicorn itself is replaced by a recorder here (``test_api_uvicorn.py`` runs the real one),
so these tests check the command's decisions, not the server. The one exception is Ctrl-C,
which only a process's main thread receives: that test runs the real server in a child.
"""

import logging
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from conftest import FakeOllama, MakeConfig, use_fakes
from pydantic import ValidationError

from rag_qa.api import server
from rag_qa.components import OLLAMA_HINT
from rag_qa.schema import is_loopback
from rag_qa.settings import ServerSettings, describe_settings_error


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[uvicorn.Config]:
    """Record the uvicorn configs ``rag-serve`` would run, and run none."""
    configs: list[uvicorn.Config] = []

    def record(self: uvicorn.Server, sockets: Any = None) -> None:
        configs.append(self.config)
        self.started = True

    monkeypatch.setattr(uvicorn.Server, "run", record)
    return configs


def ollama_config(make_config: MakeConfig, base_url: str, model: str = "mistral") -> Path:
    """The fakes' config, with an Ollama model at ``base_url`` that is checked at start-up."""

    def edit(c: dict[str, Any]) -> None:
        use_fakes(c)
        c["components"]["llms"]["probe"] = {
            "_target_": "langchain_ollama.ChatOllama",
            "model": model,
            "base_url": base_url,
            "validate_model_on_init": True,
        }
        c["pipeline"]["query"]["llm"] = "components.llms.probe"

    return make_config(edit)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def dead_url() -> str:
    return f"http://127.0.0.1:{free_port()}"


def test_a_non_loopback_host_without_a_token_is_refused_before_the_config_loads(
    capsys: pytest.CaptureFixture[str], ran: list[uvicorn.Config]
) -> None:
    status = server.main(["--host", "0.0.0.0", "--config", "/nonexistent/config.yaml"])
    err = capsys.readouterr().err
    assert status == server.EXIT_CANNOT_START
    assert "refusing to listen on 0.0.0.0 without a credential" in err
    assert "RAG_API_KEYS_FILE" in err and "RAG_API_TOKEN" in err
    assert "Traceback" not in err
    assert ran == []


def test_a_non_loopback_host_from_the_environment_is_refused_too(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, ran: list[uvicorn.Config]
) -> None:
    monkeypatch.setenv("RAG_API_HOST", "192.168.1.10")
    assert server.main([]) == server.EXIT_CANNOT_START
    assert "refusing to listen on 192.168.1.10" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("variable", "value", "problem"),
    [
        ("RAG_API_MAX_CONCURRENT", "0", "RAG_API_MAX_CONCURRENT: Input should be greater than"),
        ("RAG_API_MAX_CONCURRENT", "many", "RAG_API_MAX_CONCURRENT: Input should be a valid"),
        ("RAG_API_PORT", "70000", "RAG_API_PORT: Input should be less than"),
        ("RAG_API_TOKEN", "two words", "RAG_API_TOKEN: must be visible ASCII"),
        ("RAG_API_TOKEN", "sécret", "RAG_API_TOKEN: must be visible ASCII"),
        # Addresses only, never a range (DEC-23, design review 2): a published port's
        # connections come from the network's gateway, inside its range.
        ("RAG_API_TRUSTED_PROXIES", "172.18.0.0/16", "RAG_API_TRUSTED_PROXIES: must be IP"),
        ("RAG_API_TRUSTED_PROXIES", "*", "RAG_API_TRUSTED_PROXIES: must be IP"),
        ("RAG_API_TRUSTED_PROXIES", "caddy", "RAG_API_TRUSTED_PROXIES: must be IP"),
        ("RAG_API_TRUSTED_PROXIES", "172.18.0.10,", "RAG_API_TRUSTED_PROXIES: must be IP"),
    ],
)
def test_invalid_settings_stop_the_start_and_never_echo_a_value(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    ran: list[uvicorn.Config],
    variable: str,
    value: str,
    problem: str,
) -> None:
    monkeypatch.setenv(variable, value)
    assert server.main([]) == server.EXIT_CANNOT_START
    err = capsys.readouterr().err
    assert problem in err
    assert value not in err  # a token's own value must never reach a terminal or a log
    assert ran == []


def test_a_config_error_stops_the_start(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, ran: list[uvicorn.Config]
) -> None:
    assert server.main(["--config", str(tmp_path / "missing.yaml")]) == server.EXIT_CANNOT_START
    assert "Config file not found" in capsys.readouterr().err
    assert ran == []


def test_ollama_down_at_start_up_is_a_reason_and_a_hint_not_a_traceback(
    capsys: pytest.CaptureFixture[str], make_config: MakeConfig, ran: list[uvicorn.Config]
) -> None:
    path = ollama_config(make_config, dead_url())
    assert server.main(["--config", str(path)]) == server.EXIT_CANNOT_START
    err = capsys.readouterr().err
    assert "cannot build the language model components.llms.probe" in err
    assert "Failed to connect to Ollama" in err
    assert OLLAMA_HINT in err
    assert "Traceback" not in err
    assert ran == []


def test_a_model_ollama_lacks_is_named_at_start_up(
    capsys: pytest.CaptureFixture[str],
    make_config: MakeConfig,
    fake_ollama: FakeOllama,
    ran: list[uvicorn.Config],
) -> None:
    path = ollama_config(make_config, fake_ollama.url, model="qwen2:7b")
    assert server.main(["--config", str(path)]) == server.EXIT_CANNOT_START
    assert "Model `qwen2:7b` not found in Ollama" in capsys.readouterr().err
    assert ran == []


def test_with_ollama_up_it_runs_uvicorn_on_the_given_address(
    make_config: MakeConfig, fake_ollama: FakeOllama, ran: list[uvicorn.Config]
) -> None:
    path = ollama_config(make_config, fake_ollama.url)
    assert server.main(["--config", str(path), "--port", "8123"]) == server.EXIT_OK
    (config,) = ran
    assert (config.host, config.port) == ("127.0.0.1", 8123)
    assert config.timeout_graceful_shutdown == server.GRACEFUL_SHUTDOWN_S
    assert fake_ollama.requests.count("/api/tags") == 2  # validate_model_on_init, then the ping
    # uvicorn's lines go through our formatter (S3-7): no logging config of its own.
    assert (config.log_config, config.log_level) == (None, "info")
    # No one's X-Forwarded-For is believed, loopback's included (DEC-23): never uvicorn's default.
    assert config.forwarded_allow_ips == []


def test_the_trusted_proxies_are_what_uvicorn_believes_and_nothing_else(
    make_config: MakeConfig,
    fake_ollama: FakeOllama,
    ran: list[uvicorn.Config],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Also with FORWARDED_ALLOW_IPS set: uvicorn reads it only when it is passed nothing.
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    monkeypatch.setenv("RAG_API_TRUSTED_PROXIES", " 172.18.0.10, ::1 ")
    path = ollama_config(make_config, fake_ollama.url)
    assert server.main(["--config", str(path)]) == server.EXIT_OK
    (config,) = ran
    assert config.forwarded_allow_ips == ["172.18.0.10", "::1"]


# --- the metrics listener (S3-7) ----------------------------------------------------------


def test_with_a_metrics_port_the_metrics_are_served_while_uvicorn_runs_and_not_after(
    make_config: MakeConfig, fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    port = free_port()
    monkeypatch.setenv("RAG_API_METRICS_PORT", str(port))
    scraped: list[str] = []

    def run(self: uvicorn.Server, sockets: Any = None) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
            scraped.append(response.read().decode())
        self.started = True

    monkeypatch.setattr(uvicorn.Server, "run", run)
    path = ollama_config(make_config, fake_ollama.url)
    assert server.main(["--config", str(path)]) == server.EXIT_OK
    (body,) = scraped
    assert "rag_answers_total" in body and "gen_ai_client_token_usage" in body
    # Stopped with the server: nothing listens there any more.
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=5).close()


def test_a_metrics_port_in_use_stops_the_start(
    capsys: pytest.CaptureFixture[str],
    make_config: MakeConfig,
    fake_ollama: FakeOllama,
    monkeypatch: pytest.MonkeyPatch,
    ran: list[uvicorn.Config],
) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        monkeypatch.setenv("RAG_API_METRICS_PORT", str(taken.getsockname()[1]))
        path = ollama_config(make_config, fake_ollama.url)
        assert server.main(["--config", str(path)]) == server.EXIT_CANNOT_START
    assert "cannot serve the metrics on port" in capsys.readouterr().err
    assert ran == []


def test_the_api_s_own_port_as_the_metrics_port_is_refused_before_anything_starts(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, ran: list[uvicorn.Config]
) -> None:
    monkeypatch.setenv("RAG_API_METRICS_PORT", "8123")
    assert server.main(["--port", "8123", "--config", "/nonexistent.yaml"]) == 2
    assert "RAG_API_METRICS_PORT is 8123, the API's own port" in capsys.readouterr().err
    assert ran == []


def test_an_invalid_log_format_stops_the_start_naming_the_variable(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, ran: list[uvicorn.Config]
) -> None:
    monkeypatch.setenv("RAG_LOG_FORMAT", "yaml")
    assert server.main([]) == server.EXIT_CANNOT_START
    err = capsys.readouterr().err
    assert "RAG_LOG_FORMAT: Input should be 'json' or 'console'" in err
    assert ran == []


def test_with_a_token_a_non_loopback_host_runs_and_warns_about_cleartext(
    make_config: MakeConfig,
    fake_ollama: FakeOllama,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ran: list[uvicorn.Config],
) -> None:
    monkeypatch.setenv("RAG_API_TOKEN", "s3cret")
    path = ollama_config(make_config, fake_ollama.url)
    with caplog.at_level(logging.WARNING, logger="rag_qa"):
        assert server.main(["--config", str(path), "--host", "0.0.0.0"]) == server.EXIT_OK
    assert ran[0].host == "0.0.0.0"
    assert "travel in cleartext" in caplog.text
    assert 'README, "Deployment"' in caplog.text  # the TLS recipe (S3-9)
    assert "s3cret" not in caplog.text


def test_with_a_keys_file_alone_a_non_loopback_host_runs_and_a_broken_file_is_a_warning(
    make_config: MakeConfig,
    fake_ollama: FakeOllama,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ran: list[uvicorn.Config],
    tmp_path: Path,
) -> None:
    # "No credential" means no keys file and no token (DEC-23, design review 2). A keys file
    # that cannot be used is no reason to stay down: it fails closed, and health says why.
    missing = tmp_path / "var" / "api-keys.json"
    monkeypatch.setenv("RAG_API_KEYS_FILE", str(missing))
    path = ollama_config(make_config, fake_ollama.url)
    with caplog.at_level(logging.WARNING, logger="rag_qa"):
        assert server.main(["--config", str(path), "--host", "0.0.0.0"]) == server.EXIT_OK
    assert ran[0].host == "0.0.0.0"
    assert "travel in cleartext" in caplog.text
    assert "the keys file does not exist" in caplog.text


@pytest.mark.parametrize(("raised", "started"), [(True, False), (False, False)])
def test_a_server_that_did_not_start_exits_2(
    make_config: MakeConfig,
    fake_ollama: FakeOllama,
    monkeypatch: pytest.MonkeyPatch,
    raised: bool,
    started: bool,
) -> None:
    # uvicorn exits when it cannot bind the address; a failed lifespan returns unstarted.
    def run(self: uvicorn.Server, sockets: Any = None) -> None:
        self.started = started
        if raised:
            raise SystemExit(1)

    monkeypatch.setattr(uvicorn.Server, "run", run)
    path = ollama_config(make_config, fake_ollama.url)
    assert server.main(["--config", str(path)]) == server.EXIT_CANNOT_START


def test_a_server_stopped_with_ctrl_c_exits_0(
    make_config: MakeConfig, fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    # After its graceful shutdown, uvicorn re-raises the SIGINT it captured, and asyncio's
    # runner turns that into KeyboardInterrupt out of run() (S2-9's end-to-end run).
    def run(self: uvicorn.Server, sockets: Any = None) -> None:
        self.started = True
        raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn.Server, "run", run)
    path = ollama_config(make_config, fake_ollama.url)
    assert server.main(["--config", str(path)]) == server.EXIT_OK


#: ``rag-serve`` with the real uvicorn and no Ollama, Qdrant server or models: a stub app,
#: no preflight, and an in-memory store for its Qdrant check. The child cannot see the
#: suite's fixture, and without its own store it would ask the real server on
#: localhost:6333, and pass only while one runs (found by S3-2's Verification 3).
CTRL_C_CHILD = """
import sys
from fastapi import FastAPI
from qdrant_client import QdrantClient
import rag_qa.vectorstore
rag_qa.vectorstore.connect = lambda *args, **kwargs: QdrantClient(":memory:")
from rag_qa.api import server
from rag_qa.components import Preflight
server.preflight = lambda config: Preflight()
server.create_app = lambda config, settings: FastAPI()
sys.exit(server.main(sys.argv[1:]))
"""


def test_ctrl_c_stops_the_real_server_with_exit_0_and_no_traceback(
    make_config: MakeConfig,
) -> None:
    """Found in S2-9's end-to-end run: the shutdown completed, then a KeyboardInterrupt
    traceback and status 130, where the docs promise 0. Signals reach only a main thread,
    so this runs ``main`` in a child process and sends it a real SIGINT."""
    path = make_config(use_fakes)
    port = free_port()
    child = subprocess.Popen(
        [sys.executable, "-c", CTRL_C_CHILD, "--config", str(path), "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            assert child.poll() is None, child.communicate()[0]
            assert time.monotonic() < deadline, "rag-serve did not start listening"
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.05)
        child.send_signal(signal.SIGINT)
        output, _ = child.communicate(timeout=30)
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate()
    assert "Application shutdown complete" in output
    assert "Traceback" not in output, output
    assert child.returncode == server.EXIT_OK


@pytest.mark.parametrize("port", ["0", "65536", "http"])
def test_a_port_out_of_range_is_a_usage_error(
    port: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        server.main(["--port", port])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("127.8.9.10", True),
        ("::1", True),
        ("localhost", True),
        ("LocalHost", True),
        ("0.0.0.0", False),
        ("::", False),
        ("192.168.1.10", False),
        ("localhost.example.com", False),
        ("my-laptop", False),
        ("", False),
    ],
)
def test_loopback_is_localhost_or_a_loopback_address(host: str, loopback: bool) -> None:
    assert is_loopback(host) is loopback


def test_server_settings_default_to_a_tokenless_loopback_server() -> None:
    settings = ServerSettings()
    assert (settings.token, settings.max_concurrent, settings.host, settings.port) == (
        None,
        1,
        "127.0.0.1",
        8000,
    )


def test_an_empty_token_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_TOKEN", "")
    assert ServerSettings().token is None


def test_a_settings_error_names_the_variable_without_its_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_API_TOKEN", "pass word")
    with pytest.raises(ValidationError) as exc:
        ServerSettings()
    described = describe_settings_error(exc.value)
    assert described.startswith("RAG_API_TOKEN: must be visible ASCII")
    assert "pass word" not in described


def test_ollama_down_is_caught_even_without_validate_model_on_init(
    capsys: pytest.CaptureFixture[str],
    make_config: MakeConfig,
    monkeypatch: pytest.MonkeyPatch,
    ran: list[uvicorn.Config],
) -> None:
    # The model builds without asking Ollama; the start-up ping asks instead.
    path = ollama_config(make_config, dead_url())
    text = path.read_text().replace("validate_model_on_init: true", "validate_model_on_init: false")
    path.write_text(text)
    assert server.main(["--config", str(path)]) == server.EXIT_CANNOT_START
    err = capsys.readouterr().err
    assert "the language model components.llms.probe did not answer within 2 s" in err
    assert OLLAMA_HINT in err
    assert ran == []
