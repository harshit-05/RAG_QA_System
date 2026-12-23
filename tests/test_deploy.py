"""The deploy files, held together (S3-9; DEC-23, DEC-24).

compose.yaml, .env.example, the Caddyfile, Prometheus's config, config.yaml, the Dockerfile
and CI's workflow each name an address, a port, a limit, a model or an image that another one
must match, and nothing else would notice them drift apart: a variable compose reads that
``.env.example`` does not name, a trusted proxy that is not Caddy's address, a body limit that
is not the app's. Hermetic: the files are read as text and YAML, and Docker never runs.
"""

import ipaddress
import re
from typing import Any

import yaml
from conftest import REAL_CONFIG, REPO_ROOT
from starlette.routing import compile_path

from rag_qa.api.app import create_app
from rag_qa.api.limits import MAX_BODY_BYTES
from rag_qa.api.server import GRACEFUL_SHUTDOWN_S
from rag_qa.config import load_config
from rag_qa.settings import ServerSettings

COMPOSE_TEXT = (REPO_ROOT / "compose.yaml").read_text()
COMPOSE: dict[str, Any] = yaml.safe_load(COMPOSE_TEXT)
SERVICES: dict[str, Any] = COMPOSE["services"]
APP: dict[str, Any] = SERVICES["app"]
ENV_EXAMPLE = (REPO_ROOT / ".env.example").read_text()
CADDYFILE = (REPO_ROOT / "deploy" / "Caddyfile").read_text()
DOCKERFILE = (REPO_ROOT / "Dockerfile").read_text()
CI = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text()
PROMETHEUS: dict[str, Any] = yaml.safe_load(
    (REPO_ROOT / "deploy" / "prometheus" / "prometheus.yml").read_text()
)

#: How long the OpenTelemetry exporter waits for a collector at shutdown, in seconds: the
#: SDK's default ``OTEL_EXPORTER_OTLP_TIMEOUT``, which compose leaves alone (S3-7b).
OTLP_TIMEOUT_S = 10

#: An image named by tag and pinned by its index digest.
PINNED = re.compile(r"(?P<name>[a-z0-9][\w./-]*:[\w.-]+)@sha256:(?P<digest>[0-9a-f]{64})")


def code(text: str) -> str:
    """``text`` without its comment lines: what a file says, not what its notes mention."""
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def names_in_the_example() -> set[str]:
    return {line.split("=", 1)[0] for line in code(ENV_EXAMPLE).splitlines() if "=" in line}


def test_every_variable_compose_reads_is_named_in_the_env_example() -> None:
    read = set(re.findall(r"\$\{([A-Z_][A-Z0-9_]*)", code(COMPOSE_TEXT)))
    assert read >= {"RAG_UID", "RAG_GID", "RAG_QDRANT_API_KEY"}  # the scan sees them
    assert read <= names_in_the_example()


def test_the_required_variables_stop_compose_when_empty() -> None:
    # `:?` refuses unset and empty alike: Qdrant 1.19.2 reads an empty key as no key at all.
    key = SERVICES["qdrant"]["environment"]["QDRANT__SERVICE__API_KEY"]
    assert key.startswith("${RAG_QDRANT_API_KEY:?")
    assert APP["environment"]["RAG_QDRANT_API_KEY"].startswith("${RAG_QDRANT_API_KEY:?")
    assert re.fullmatch(r"\$\{RAG_UID:\?[^}]*\}:\$\{RAG_GID:\?[^}]*\}", APP["user"])


def test_qdrant_serves_no_web_ui() -> None:
    # Its dashboard is served without the key, and the weekly scan's ignores for the Node
    # packages in its bundle say it is never served (.trivyignore.images.yaml).
    assert SERVICES["qdrant"]["environment"]["QDRANT__SERVICE__ENABLE_STATIC_CONTENT"] == "false"


def test_caddy_is_the_one_trusted_proxy_and_the_app_publishes_no_port() -> None:
    # DEC-23: X-Forwarded-For is believed from Caddy's own address, never the network's range,
    # and a published port's connections would come from the network's gateway, inside it.
    caddy = SERVICES["caddy"]["networks"]["stack"]["ipv4_address"]
    assert APP["environment"]["RAG_API_TRUSTED_PROXIES"] == caddy
    (pool,) = COMPOSE["networks"]["stack"]["ipam"]["config"]
    address = ipaddress.ip_address(caddy)
    assert address in ipaddress.ip_network(pool["subnet"])
    assert address not in ipaddress.ip_network(pool["ip_range"])  # no other container gets it
    assert "ports" not in APP and "network_mode" not in APP


def test_the_app_gets_an_allowlist_of_variables_and_never_the_whole_env_file() -> None:
    # .env is also what a host shell loads: a RAG_QDRANT_URL meant for the host would
    # otherwise override the overlay inside the container.
    assert "env_file" not in APP
    assert not any(
        name.startswith(("RAG_QDRANT_URL", "RAG_CONFIG=")) for name in APP["environment"]
    )


def test_var_is_a_folder_mount_holding_the_keys_file_and_never_created_by_docker() -> None:
    # Caveat 33: a file mounted on its own keeps its old inode when rag-keys replaces it. And
    # a var/ Docker created would be root's, which the app could not write.
    (var,) = [v for v in APP["volumes"] if isinstance(v, dict) and v["target"] == "/app/var"]
    assert (var["type"], var["source"], var["bind"]["create_host_path"]) == ("bind", "./var", False)
    assert APP["environment"]["RAG_API_KEYS_FILE"].startswith("/app/var/")
    assert "./corpus:/app/corpus:ro" in APP["volumes"]


def test_the_app_names_the_overlay_it_mounts() -> None:
    overlay = APP["environment"]["RAG_CONFIG_OVERLAY"]
    assert f"./config.docker.yaml:{overlay}:ro" in APP["volumes"]
    assert (REPO_ROOT / "config.docker.yaml").is_file()


def test_prometheus_scrapes_the_port_the_app_serves_its_metrics_on() -> None:
    (job,) = PROMETHEUS["scrape_configs"]
    (found,) = job["dns_sd_configs"]
    assert found["names"] == ["app"]
    assert str(found["port"]) == APP["environment"]["RAG_API_METRICS_PORT"]


def test_caddy_balances_the_app_s_replicas_on_the_port_the_app_listens_on() -> None:
    upstream = re.search(r"dynamic a \{\s*name (\S+)\s*port (\d+)", CADDYFILE)
    assert upstream is not None
    assert upstream.group(1) == "app"
    assert int(upstream.group(2)) == ServerSettings().port  # compose leaves RAG_API_PORT alone
    assert "RAG_API_PORT" not in APP["environment"]
    assert "flush_interval" not in code(CADDYFILE)


def test_the_replica_count_is_a_setting_every_up_reads() -> None:
    # `--scale app=2` holds for one command: the next plain `up`, an upgrade's, went back to
    # one replica without a word (S3-9's first review).
    assert APP["deploy"]["replicas"] == "${RAG_APP_REPLICAS:-1}"
    readme = (REPO_ROOT / "README.md").read_text()
    assert "--scale" not in code(COMPOSE_TEXT) + readme


def test_caddy_s_body_limit_is_the_app_s() -> None:
    # "64KiB" is 65,536 bytes to Caddy's go-humanize; "64KB" would be 64,000.
    (size,) = re.findall(r"max_size (\S+)", CADDYFILE)
    assert MAX_BODY_BYTES % 1024 == 0
    assert size == f"{MAX_BODY_BYTES // 1024}KiB"


def test_caddy_keeps_readiness_inside_and_passes_liveness() -> None:
    # /v1/health needs no key (DEC-23) and names the live generation, the document count and
    # what is down. The wildcard matters: Starlette's route ends in `$`, which also matches
    # before a final newline, so the app answers /v1/health%0a, and a list of exact paths let
    # it through (S3-9's second review).
    rules = code(CADDYFILE)
    block = re.search(r"@readiness \{\s*path (\S+)\s*not path (\S+)\s*\}", rules)
    assert block is not None
    refused, passed = block.groups()
    assert re.search(r"^\s*respond @readiness 404$", rules, flags=re.MULTILINE)
    assert passed == "/v1/health/live"
    assert refused.endswith("*") and refused.count("*") == 1
    routes = create_app(load_config(REAL_CONFIG), ServerSettings()).openapi()["paths"]
    assert {"/v1/health", "/v1/health/live"} <= routes.keys()
    readiness, _, _ = compile_path("/v1/health")
    assert readiness.match("/v1/health\n")  # the reason for the wildcard
    for path in ("/v1/health", "/v1/health/", "/v1/health\n"):
        assert path.startswith(refused.removesuffix("*")) and path != passed


def test_caddy_s_ports_are_on_this_machine_until_the_bind_address_says_otherwise() -> None:
    # The default site is localhost, which only this machine can use.
    assert SERVICES["caddy"]["ports"] == [
        "${RAG_BIND_ADDRESS:-127.0.0.1}:80:80",
        "${RAG_BIND_ADDRESS:-127.0.0.1}:443:443",
    ]
    for name, service in SERVICES.items():
        for port in service.get("ports", []):
            assert port.startswith(("127.0.0.1:", "${RAG_BIND_ADDRESS:-127.0.0.1}:")), name


def test_the_app_reads_this_checkout_s_config_over_the_image_s_copy() -> None:
    # One config.yaml for the host's rag-ingest and the stack's ingest jobs. The image keeps a
    # copy at the same path: its models are that one's, and CI's smoke run mounts nothing.
    assert "./config.yaml:/app/config.yaml:ro" in APP["volumes"]
    assert "COPY config.yaml /app/config.yaml" in code(DOCKERFILE)


def test_every_service_s_log_is_capped() -> None:
    for name, service in SERVICES.items():
        assert service["logging"]["driver"] == "json-file", name
        assert {"max-size", "max-file"} <= service["logging"]["options"].keys(), name


def test_qdrant_reports_no_usage_to_its_vendor() -> None:
    assert SERVICES["qdrant"]["environment"]["QDRANT__TELEMETRY_DISABLED"] == "true"


def test_ci_runs_the_hosted_fallback_s_tests_with_its_extra() -> None:
    # The suite skips the module without the extra, so its own step is all that runs it. It
    # comes before the Audit step, which then sees the fallback variant's packages too.
    steps = yaml.safe_load(CI)["jobs"]["check"]["steps"]
    runs = {step.get("name"): number for number, step in enumerate(steps)}
    step = steps[runs["Test the hosted fallback"]]["run"]
    assert step == "uv run --extra fallback pytest tests/test_fallback_openai.py"
    assert runs["Test"] < runs["Test the hosted fallback"] < runs["Audit"]


def test_the_pulled_model_is_the_one_the_config_answers_with() -> None:
    config = load_config(REAL_CONFIG)
    model = config.component(config.pipeline.query.llm).spec()["model"]
    (command,) = SERVICES["ollama-pull"]["command"]
    assert f"ollama show {model} " in command and command.endswith(f"ollama pull {model}")


def test_the_stop_grace_period_outlasts_the_shutdown_and_a_dead_collector() -> None:
    # S3-7b's first review: answers in flight get GRACEFUL_SHUTDOWN_S, then the span flush waits
    # up to the exporter's timeout; Docker's default 10 s would SIGKILL rag-serve (137).
    grace = re.fullmatch(r"(\d+)s", APP["stop_grace_period"])
    assert grace is not None
    assert int(grace.group(1)) > GRACEFUL_SHUTDOWN_S + OTLP_TIMEOUT_S
    assert APP["init"] is True  # 143 on a SIGTERM, not 0 (DEC-24)


def test_every_image_is_pinned_by_digest_and_alike_wherever_it_is_named() -> None:
    named = [s["image"] for s in SERVICES.values() if "build" not in s]
    assert named and all(PINNED.fullmatch(image) for image in named), named
    found: dict[str, set[str]] = {}
    for text in (COMPOSE_TEXT, CI, DOCKERFILE):
        for match in PINNED.finditer(code(text)):
            found.setdefault(match["name"], set()).add(match["digest"])
    assert {name for name, digests in found.items() if len(digests) > 1} == set()
    # The Dockerfile's two bases, and compose's images, are all among them.
    assert {"debian:trixie-slim", "ghcr.io/astral-sh/uv:0.11.8"} <= found.keys()
    assert {PINNED.fullmatch(image)["name"] for image in named} <= found.keys()


def test_no_image_in_compose_or_ci_is_named_by_tag_alone() -> None:
    for text in (COMPOSE_TEXT, CI):
        for value in re.findall(r"^[ \t]*image:[ \t]*(\S+)", code(text), flags=re.MULTILINE):
            assert value == "rag-qa:local" or PINNED.fullmatch(value), value


def test_the_weekly_scan_covers_every_image_the_stack_and_its_build_use() -> None:
    # DEC-24, design review 2: every pinned third-party image is scanned weekly. A new image in
    # compose or a new base in the Dockerfile that the matrix missed would go unscanned.
    matrix = yaml.safe_load(CI)["jobs"]["scan-images"]["strategy"]["matrix"]["image"]
    assert all(PINNED.fullmatch(image) for image in matrix), matrix
    used = {s["image"] for s in SERVICES.values() if "build" not in s}
    used |= set(re.findall(r"^ARG \w+_IMAGE=(\S+)$", DOCKERFILE, flags=re.MULTILINE))
    assert set(matrix) == used


def ignores(name: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = yaml.safe_load((REPO_ROOT / name).read_text())[
        "vulnerabilities"
    ]
    return entries


def test_every_trivy_ignore_states_its_reason_and_expires() -> None:
    # DEC-24's policy: a statement, and an expired_at at most 90 days out. The weekly scan's
    # ignores each name their image's binary or package, so none hides a finding elsewhere.
    for name in (".trivyignore.yaml", ".trivyignore.images.yaml"):
        for entry in ignores(name):
            assert entry["statement"].strip(), entry["id"]
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(entry["expired_at"])), entry["id"]
            assert entry.get("paths") or entry.get("purls"), entry["id"]


def test_the_image_s_ignores_are_the_two_audit_exceptions_and_end_with_them() -> None:
    # Caveat 37: pypdf's exception and transformers', in pip-audit's steps and Trivy's alike,
    # ending on one date. Trivy names an advisory by its CVE and pip-audit's steps by its GHSA
    # id, which the entry's comment gives: each must be in both steps, so neither drifts.
    (end,) = set(re.findall(r"> (\d{4}-\d{2}-\d{2}) \]\]; then", CI))
    allowed = (["pkg:pypi/pypdf@6.19.0"], ["pkg:pypi/transformers@5.17.0"])
    text = (REPO_ROOT / ".trivyignore.yaml").read_text()
    advisories = dict(re.findall(r"id: (CVE-[\d-]+)  # (GHSA-[\w-]+)$", text, flags=re.MULTILINE))
    for entry in ignores(".trivyignore.yaml"):
        assert entry["purls"] in allowed
        assert str(entry["expired_at"]) == end
        assert code(CI).count(f"--ignore-vuln {advisories[entry['id']]}") == 2, entry["id"]


def test_the_eval_audit_carries_the_main_audit_s_ignores_and_three_of_its_own() -> None:
    steps = {step.get("name"): step for step in yaml.safe_load(CI)["jobs"]["check"]["steps"]}
    main = set(re.findall(r"--ignore-vuln (\S+)", steps["Audit"]["run"]))
    extra = set(re.findall(r"--ignore-vuln (\S+)", steps["Audit the eval extra"]["run"]))
    assert len(main) == 24  # pypdf's nineteen, transformers' one and orjson's four
    # diskcache's, ragas's and pillow's, with no fixed release (DEC-24).
    assert extra - main == {"PYSEC-2026-2447", "PYSEC-2026-3046", "GHSA-rr9w-vmjp-9cg9"}
    assert main <= extra


def test_the_image_installs_cpu_torch_runs_offline_and_as_no_root() -> None:
    dockerfile = code(DOCKERFILE)
    assert "uv sync --locked --no-dev --no-install-project" in dockerfile
    assert "uv sync --locked --no-dev --no-editable" in dockerfile
    assert "--no-default-groups" not in dockerfile and "pip install" not in dockerfile
    assert "endswith('+cpu')" in dockerfile  # the build's own check
    assert "HF_HUB_OFFLINE=1" in dockerfile and "HF_HUB_DISABLE_PROGRESS_BARS=1" in dockerfile
    (user,) = re.findall(r"^USER (\S+)$", dockerfile, flags=re.MULTILINE)
    assert not user.startswith(("0", "root"))
    assert "/v1/health/live" in dockerfile.split("HEALTHCHECK", 1)[1]


def test_the_image_trusts_certifi_s_locked_bundle_where_tls_is_used() -> None:
    # The base has no CA store, and hf-xet (the weights' download) and httpx2 (openai's client,
    # the hosted fallback) trust only the system's. So SSL_CERT_FILE names certifi's bundle in
    # the locked environment, for the models stage and at run time, and never in build, where
    # uv would read it before that environment exists. A Python upgrade moves the path.
    major_minor = ".".join((REPO_ROOT / ".python-version").read_text().split(".")[:2]).strip()
    bundle = f"/app/.venv/lib/python{major_minor}/site-packages/certifi/cacert.pem"
    stages = re.split(r"^FROM ", code(DOCKERFILE), flags=re.MULTILINE)[1:]
    by_name = {stage.split()[2]: stage for stage in stages}
    found = {name: re.findall(r"SSL_CERT_FILE=(\S+)", stage) for name, stage in by_name.items()}
    assert found == {"uv": [], "build": [], "models": [bundle], "runtime": [bundle]}
    assert "cert_store_stats()['x509_ca']" in by_name["runtime"]  # the build's own check
    assert re.search(r'^name = "certifi"$', (REPO_ROOT / "uv.lock").read_text(), re.MULTILINE)


def test_the_build_context_is_an_allowlist_that_never_lets_dot_env_in() -> None:
    lines = code((REPO_ROOT / ".dockerignore").read_text()).split()
    assert lines[0] == "*"
    assert not any(line.startswith("!") and ".env" in line for line in lines)
    assert not any(line in ("!corpus", "!corpus/", "!var", "!var/") for line in lines)
    # Never src/ whole: the wheel takes any file in the package's folder, a .env among them,
    # and the image installs the wheel. A new kind of file the package needs is added here.
    assert [line for line in lines if line.startswith("!src")] == [
        "!src/**/*.py",
        "!src/rag_qa/py.typed",
    ]
    package = [p for p in (REPO_ROOT / "src").rglob("*") if p.is_file()]
    needed = {p.name for p in package if p.suffix not in (".py", ".pyc")}
    assert needed == {"py.typed"}
