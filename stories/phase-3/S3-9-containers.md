# S3-9: Containers, compose, TLS and CI scanning

| | |
| --- | --- |
| **Status** | Done 2026-12-23 (PR #29, merged 2026-12-23 as `48e85cd`; CI green on `main` after the merge, run 51414705843, and the image scan run by hand, run 51417112336). Both reviews are done, their findings fixed (below, "First review" and "Second review"). Plan approved 2026-10-27 (below, "Plan"), on Opus 5.5 at max effort, as routed. The pre-v1.0 review (2026-11-15, below) read the uncommitted tree: no blocker, eight proposals for this story. The maintainer decided them on 2026-12-23 (below). The close-out record is below. |
| **Closes** | SRS §11 (CI: container build and vulnerability scan, merges blocked on red; containerization; config management); SRS §8.3 (environment overlays); SRS §9 LLM05 (the image scanned); DEC-24; backlog: the Docker image's install, its stop signal and a forced stop; the audit-gate policy; TLS; the retrieval deadline that is not a hard bound (moved from S3-7); the model loader's progress bar in JSON logs (S3-7); the name-based no-secrets rule and the Qdrant URL in a job's error text (moved from S3-8) |
| **Depends on** | S3-8 |
| **Model** | Opus 5.5 at max effort (Docker and CI surface new to this repository, with known traps: the torch variant, PID 1's signals, SSE through a proxy) |
| **Plan-first** | yes |
| **Branch** | `feat/s3-9-containers`. Risky: CI changes (the `workflow` scope, caveat 13), a supply-chain decision, and the first network-facing deployment. |

## Goal

The system runs as a container stack from one command, with TLS at the edge, and CI builds
and scans what it ships.

- **The image** installs CPU torch only, carries its models, and runs offline.
- **Compose** wires the app, Qdrant and Ollama, as SRS §11 asks. Caddy terminates TLS and
  balances app replicas, which shows NFR-5 for real.
- **An overlay** adapts the config to the container network without editing it (§8.3).
- **CI scans the image and the repository** with Trivy, run as a binary pinned by its
  hash (caveat 30), under a written policy for advisories with no fix.

Design: ARCHITECTURE.md §3.1, DEC-24.

## Scope

**If the plan-first step splits it** (design review 1), the seam is the stack (the image,
compose, the overlay and TLS) against CI's scanning (the `container` job, Trivy, the
`langchain` bump with the audit policy, the weekly run and the ruleset).

- **`Dockerfile`**, multi-stage; every base image pinned by digest.
  - **Install:** `ghcr.io/astral-sh/uv:0.11.8` on `debian:trixie-slim`, with uv-managed
    CPython 3.12.13 (`.python-version`). `uv sync --locked --no-dev --no-install-project`,
    then the source, then `uv sync --locked --no-dev --no-editable`. **Never** `pip install
    .` or `--no-default-groups` (the backlog line; CLAUDE.md).
  - **A build step fails unless** torch's version ends in `+cpu`, and no `nvidia-*`
    distribution is installed.
  - **A `models` stage** runs `build_embedder` and `build_reranker` on `config.yaml`, as
    CI's warm-up does, then copies the Hugging Face cache into the runtime.
  - **Runtime:**
    - any non-root uid, the one compose gives it: the models readable by all, nothing
      written outside `var/` (design review 2);
    - `HF_HUB_OFFLINE=1`;
    - `HF_HUB_DISABLE_PROGRESS_BARS=1` (S3-7's first review): a container's stderr is no
      terminal, so the logs are JSON lines, and the model loader's `Loading weights` bar
      would print between them. huggingface_hub reads it at import, so it is set in the
      image, not in code;
    - `HEALTHCHECK` on `/v1/health/live`;
    - `ENTRYPOINT ["rag-serve"]`, `CMD ["--host", "0.0.0.0"]`, which needs a key or a token:
      DEC-18's refusal stands.
- **`.dockerignore`:** `.git`, `var/`, `vectorstore/`, `backups/`, the virtual
  environment, and the caches.
- **Overlays (§8.3).**
  - `RAG_CONFIG_OVERLAY` (in `settings.py`) names a YAML file that `config.py` deep-merges
    over the base before validating: mappings merge, lists and scalars replace.
  - Paths resolve against the base config's folder.
  - Nothing is loaded unless named, and README says why.
  - **`config.docker.yaml`** (committed) sets `base_url: http://ollama:11434` on the llm
    entries (a runtime key) and the store's `url: http://qdrant:6333`.
  - **Tests:** the merge rules, and the six fingerprint parts unchanged by an overlay that
    sets only runtime keys.
- **`compose.yaml`**, extending S3-2's; every image pinned by digest.
  - **`qdrant`:** v1.19.2's `-unprivileged` image (S3-2), published on 127.0.0.1 only, with
    its API key from `.env` (`RAG_QDRANT_API_KEY`).
  - **`ollama`:** 0.22.1, the host's version (ADR-025), with a named volume and a one-shot
    `ollama-pull` service for the configured model. README: unload the host daemon's model
    first (`ollama stop mistral`), since both would hold about 5 GB, and the other way round
    before a host `rag-query`, which talks to the host's Ollama.
  - **The cost, surfaced before the first `docker compose up`** (CLAUDE.md; design review 1):
    the pull downloads mistral again, about 4.1 GB, since the container keeps its own
    models, and the image build downloads CPU torch, the stack and both HF models.
  - **`app`:**
    - the image, with `init: true` and an `env_file` of `.env`;
    - **`user: "${UID}:${GID}"`, the host user's, both set in `.env`,** since neither bash
      nor zsh exports them (design review 2). The lock, the job database and the keys file
      in `var/` are shared with the host's CLI, and under another uid neither side can use
      the other's files (caveat 33). `_writer_lock` turns a `PermissionError` on the lock
      file into exit 2, naming the file;
    - mounts: `./var` (the lock, the job database and the keys file, shared with the host's
      CLI), `./corpus` read-only, and the overlay;
    - no published port: only Caddy reaches it;
    - it waits for healthy dependencies (`depends_on`);
    - it scales with `--scale app=2`.
  - **`caddy`:** 2.11.7, with a `deploy/Caddyfile`.
    - **A fixed address** on a subnet compose defines: the one address
      `RAG_API_TRUSTED_PROXIES` names (DEC-23, design review 2).
    - **TLS:** `tls internal` for a local name; ACME when a public name is set.
    - **Upstreams:** `reverse_proxy` over the `app` replicas, health-checked on
      `/v1/health/live`. Liveness, not readiness: a stack with no index must still accept
      the ingest that builds one.
    - **SSE and bodies:** `flush_interval -1`, and `request_body max_size 64KB`.
  - **Profile `observability`:** Jaeger 2.22.0, Prometheus v3.15.0 (scraping the app's
    metrics port on the internal network) and Alertmanager v0.34.1, with S3-7b's files.
    - **The app's environment for them** (S3-7b's close-out): `RAG_API_METRICS_PORT=9464`,
      the port `deploy/prometheus/prometheus.yml` discovers the `app` replicas on, and
      `OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318`. Tracing keys on that generic
      variable: `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` alone turns nothing on, and set beside it
      the spans go there while the start-up line names the generic one (S3-7b's second
      review). The Deployment section says so.
    - **Checking the traces:** Jaeger 2.22's query API is `/api/v3/` (`/api/v3/services`,
      `/api/v3/traces?query.service_name=…`); the older `/api/services` answers 404.
    The metrics port carries no token (S3-7), so it is never published. `rag-serve` binds
    it where the API listens, `0.0.0.0` in the container, so only a published port would
    expose it beyond the internal network.
- **The retrieval deadline that is not a hard bound** (moved from S3-7; the backlog line).
  qdrant-client 1.19.1's `get_aliases`, `get_collection(s)` and `info` take no per-call
  timeout, so against a Qdrant that accepts and never answers, a retrieval under
  `deadline_s: 15` takes 20.2 s. Reproduce it with `docker compose pause qdrant`. Then
  either cap every request inside the deadline, or state the bound as `deadline_s` plus
  `timeout_s` (25 s) in the README and DEC-21's note. Capping must not fail healthy reads
  late in a slow retrieval, as under caveat 26's CPU contention.
  - **`.env.example`** (committed): every variable named, `UID` and `GID` included, no
    values. `.env` stays gitignored.
- **Two lines moved from S3-8** (its plan, Q2; the maintainer, 2026-10-26).
  - **The config's no-secrets rule is name-based** (S3-6's first review).
    `Components.check_api_keys` refuses `api_key` and `*_api_key`, in any case and depth;
    `default_headers: {Authorization: …}` or `{x-api-key: …}`, a hyphenated `api-key` and
    `token` load, and so does a plain `http://` remote `base_url`, which sends the fallback's
    key and the retrieved chunks in clear. The overlay (`RAG_CONFIG_OVERLAY`) brings configs
    from deployments here: normalise hyphens, refuse those header names, and require `https`
    unless the host is loopback; or say in the docs that the rule is best-effort.
  - **The Qdrant URL in an ingest job's error text** (S3-2's second review). `describe_error`
    passes `cannot use Qdrant at http://host:6333 (…)` through to `GET /v1/ingest/<job>`. Not
    a path, so DEC-18 holds. Since S3-8 only an `ingest` key reads a job; once Qdrant sits on
    compose's internal network, decide whether to redact the address.
- **Signals** (the backlog line). With `init: true`, `docker stop` ends `rag-serve` with
  status 143, which stays. Check, and record here:
  - the status with and without the init;
  - that the lifespan's shutdown lines appear in `docker compose logs`;
  - that a second SIGTERM does not force a stop;
  - **the shutdown with a dead trace collector** (S3-7b's first review): `GRACEFUL_SHUTDOWN_S` is
    5, and the lifespan's span flush then waits up to `OTEL_EXPORTER_OTLP_TIMEOUT` (10 s;
    measured 6.3 s against a closed port, 10.0 s against one that never answers), so a
    `docker stop`'s default 10 s can SIGKILL `rag-serve` (137, not 143) and lose the flush.
    Set `stop_grace_period` in compose (30 s), and check it with a dead `OTEL_EXPORTER_OTLP_ENDPOINT`.
- **The `eval` extra's `langchain` bump** (moved from S3-11; maintainer, design review 1):
  `uv lock --upgrade-package langchain`, and nothing else. Checked in a scratch copy on
  2026-10-15, it moves exactly five packages:
  - `langchain` 1.3.2 → 1.4.3, which fixes PYSEC-2026-2192;
  - `langgraph` 1.2.2 → 1.2.15 and `langgraph-checkpoint` 4.2.0 → 4.3.0;
  - `langgraph-sdk` 0.3.15 → 0.4.7, which fixes CVE-2026-104873;
  - `websockets` 17.1 → 16.1.1, which the main environment shares through langsmith. The main
    environment still audits clean.

  No tier-2 part moves: `judge` pins ragas and instructor, not langchain.
- **The `eval` extra's Pillow bump** (added 2026-10-22, S3-5's second review): 24 advisories
  against Pillow 12.3.0 were published on 2026-10-21 at 21:11 UTC, all fixed in 13.0.0.
  Pillow comes through ragas alone, so only the `eval` extra has it, and CI's main Audit is
  unaffected. `uv lock --upgrade-package pillow` moved Pillow alone, 12.3.0 → 13.0.0, in a
  scratch copy of S3-5's head (`8ed9cf3`). A major release, so check that `import_ragas()`
  still runs with it, as S3-3's verification 10 did. No tier-2 part moves: `judge` pins
  ragas and instructor, not Pillow.
- **CI** (needs the `workflow` scope, caveat 13).
  - **The `container` job:**
    - `docker/setup-buildx-action` v4.4.1 and `docker/build-push-action` v7.4.0, by SHA,
      with GitHub's cache, and no push;
    - a smoke run: `/v1/health/live` answers 200, `rag-ingest --help` exits 0, and torch is
      `+cpu` inside;
    - Trivy v0.75.0, as its release tarball checked against a sha256 written in `ci.yml`
      (never `aquasecurity/trivy-action`, caveat 30): `trivy image --severity
      HIGH,CRITICAL --ignore-unfixed --exit-code 1` and `trivy fs --scanners
      secret,misconfig --exit-code 1 .`.
  - **The pins, verified once** (DEC-24, design review 2), each with how it was checked in a
    comment beside it. A signature alone would have passed Trivy's March release, which went
    through the real pipeline. So a Trivy pin also needs the provenance pinned to the
    workflow, the tag and its commit; that commit on `main`; and a release 14 days old or
    more that no advisory names:

    ```bash
    gh release download v0.75.0 -R aquasecurity/trivy \
      -p 'trivy_0.75.0_Linux-64bit.tar.gz' -p trivy_0.75.0_checksums.txt
    sha256sum trivy_0.75.0_Linux-64bit.tar.gz         # = the checksums file, and GitHub's:
    gh release view v0.75.0 -R aquasecurity/trivy --json assets \
      --jq '.assets[] | select(.name == "trivy_0.75.0_Linux-64bit.tar.gz") | .digest'
    tag=$(gh api repos/aquasecurity/trivy/commits/v0.75.0 --jq .sha)
    gh attestation verify trivy_0.75.0_Linux-64bit.tar.gz -R aquasecurity/trivy \
      --signer-workflow aquasecurity/trivy/.github/workflows/reusable-release.yaml \
      --source-ref refs/tags/v0.75.0 --source-digest "$tag"
    gh api "repos/aquasecurity/trivy/compare/$tag...main" --jq .status   # ahead, or identical
    ```

    Design review 2 ran it on 2026-10-16: every check passed, and a wrong `--source-digest`
    failed with exit 1. Images are pinned by index digest
    (`docker buildx imagetools inspect <image> --format '{{json .Manifest.Digest}}'`) and
    compared with DEC-24's table. Another digest for the same immutable tag is investigated,
    not accepted.
  - **`deploy-config`** (S3-7b's job) adds `docker compose config -q`, with `.env.example`
    as the environment.
  - **The audit policy,** as DEC-24 states it:
    - `--ignore-vuln` entries only for advisories with no fixed release, each with a reason
      and a date in `ci.yml` and a STATUS.md line. One exception exists already, and S3-9
      keeps it as it is (added 2026-10-22, extended 2026-10-23 in S3-6 and 2026-10-24 in S3-7): eleven pypdf
      advisories, with a date check, until S3-11b (caveat 37). The weekly run also turns red
      on it after 2027-01-20. The `eval` extra's Audit step below carries the same eleven
      ignores under the same date check: its export holds pypdf 6.19.0 too (S3-5's second
      review);
    - `.trivyignore.yaml` entries, each with a statement and an `expired_at` at most 90 days
      out;
    - a weekly `schedule` run of the whole workflow on `main`. It also runs `trivy image`
      over every pinned third-party image, under the same policy: a fixed advisory there
      means a pin bump (design review 2);
    - an Audit step for the `eval` extra, from `uv export --no-dev --extra eval
      --no-emit-project` with no install, and torch's `+cpu` label stripped as the main Audit
      step does (caveat 12: pip-audit skips torch otherwise). After the bump, its two
      advisories have no fixed release, and are the policy's first entries: `diskcache`
      5.6.3, PYSEC-2026-2447 (unsafe unpickling, which reaches only ragas's cache folder on a
      scoring machine), and `ragas` 0.4.3, PYSEC-2026-3046 (SSRF in the multimodal
      faithfulness metric, which the judge does not use). It also carries pypdf's eleven,
      above, and Pillow's 24 are gone with its bump.
  - **The ruleset recipe,** for the maintainer to run: a `gh api` call that requires
    `check`, `eval-retrieval`, `deploy-config` and `container` on `main`. The repository is
    public, so the free plan has rulesets (checked in design review 1).
    - **It extends ruleset 25561360** (applied 2026-10-21, which requires `check`,
      `eval-retrieval` and, since S3-7b's merge, `deploy-config`) with `container`, by a PUT
      to that ruleset. It never creates a second ruleset (STATUS.md, "Now").
    - **`deploy-config` is required already:** the maintainer's PUT after S3-7b's merge
      (2026-10-26) added it. A PUT replaces the whole list, so build S3-9's from the ruleset
      as it then is (`gh api …/rulesets/25561360`), and check that all four names come back.
- **README:** a "Deployment" section covering:
  - `cp .env.example .env`, keys (`rag-keys`), `docker compose up -d`, the HTTPS address;
  - a host shell loads `.env` before a CLI talks to the stack, `set -a; . ./.env; set +a`
    (caveat 32): `settings.py` reads the environment only, and Qdrant now wants its key;
  - scaling to two replicas, and the memory note;
  - the observability profile;
  - what 143 means on stop.

  `rag-serve`'s cleartext warning now names this recipe.

## Out of scope

- Backups and their schedule (S3-10).
- Publishing the image to a registry.
- Kubernetes.

## Verification

```bash
uv run rag-eval check; echo "exit $?"                     # 0: the bump moved no tier-2 part
# no answer changed: the same contexts as S3-2's on Qdrant (§3.5, design review 1)
uv run rag-eval retrieval --contexts-out ~/dev/rag-s3-9/contexts.json
diff ~/dev/rag-s3-2/contexts-qdrant.json ~/dev/rag-s3-9/contexts.json && echo IDENTICAL
HF_HOME=$(mktemp -d) HF_HUB_OFFLINE=1 uv run pytest --cov=rag_qa -q
uv run ruff check && uv run ruff format --check && uv run mypy

# the bumps: exactly nineteen packages' version lines move: langchain's five and Pillow, then
# filelock and the twelve OpenTelemetry packages (2026-12-23). The audit below is as first
# written; ci.yml's two Audit steps have the ignores as they are now (caveat 37)
git diff main -- uv.lock | grep -E '^[-+]version = '
uv export --no-dev --extra eval --no-emit-project --no-hashes | grep -v "sys_platform == 'darwin'" \
  | sed 's/^\(torch==[^ ;]*\)+cpu/\1/' > /tmp/s3-9-eval.txt
uv run --no-sync pip-audit --no-deps --disable-pip -r /tmp/s3-9-eval.txt \
  --ignore-vuln PYSEC-2026-2447 --ignore-vuln PYSEC-2026-3046 \
  --ignore-vuln GHSA-5hx5-vpf9-5wcv --ignore-vuln GHSA-9mx8-4j7g-633p \
  --ignore-vuln GHSA-qfv9-64jg-mh7p --ignore-vuln GHSA-6vvc-x485-93v7 \
  --ignore-vuln GHSA-39mj-jf6j-2qj3 --ignore-vuln GHSA-7mh2-4gg2-979f \
  --ignore-vuln GHSA-cgf9-327m-v77c --ignore-vuln GHSA-f54x-cmq8-qg57 \
  --ignore-vuln GHSA-gmh7-3g9r-mjh5 --ignore-vuln GHSA-jr96-gvgh-j3r4 \
  --ignore-vuln GHSA-6c7f-9265-g8fw   # no known vulnerabilities

docker build -t rag-qa:s3-9 .                              # fails if torch is not +cpu
docker run --rm --entrypoint python rag-qa:s3-9 -c "import torch; print(torch.__version__)"   # +cpu
cp .env.example .env   # then fill in a token and Qdrant's key, by hand
docker compose up -d && docker compose ps                  # all healthy
curl -sk https://localhost/v1/health/live                  # 200, through Caddy's TLS
# one uid (caveat 33): an ingest job in the stack, then `uv run rag-ingest` and `rag-keys
#   revoke` on the host: no PermissionError, and the revoked key gets 401 from the stack
#   within 5 s (the keys file is in var/, mounted as a folder)
# with a keys file and no RAG_API_TOKEN: a public Host through Caddy is served, Caddy's
#   health check keeps both replicas, and a spoofed X-Forwarded-For is replaced
# ingest over HTTPS, then ask a question; with --scale app=2, both replicas serve the
# new generation, and either one reports the job
# a client dropped through Caddy during the prefill: our connection to Ollama closes
#   within ~1 s (the app's log and Ollama's journal), as DEC-14 requires
docker compose stop app; docker compose ps -a              # Exited (143); shutdown lines logged
docker compose --profile observability up -d               # Jaeger and Prometheus see the app
gh pr checks                                               # container and deploy-config green
```

## Review notes for the human

- **The Trivy step:** the sha256 is written in `ci.yml`, and the binary is checked before it
  runs.
- **The Dockerfile's install line, and its `+cpu` check.**
- **The bump's lock diff:** the five packages above, and nothing else.
- **Caddy's health check is liveness,** and its body limit matches the app's.
- **`.env.example` holds names only.**
- **One uid, the keys file in `var/`, and Caddy the only trusted proxy** (design review 2).
- **Each pin's comment** says how it was checked, as DEC-24's recipe and table require.

## Plan (approved 2026-10-27)

Approved by the maintainer, with both open questions taken as recommended (Q1, Q2). This
section is the record to cross-check the work against. The full plan, with its recipes, is
`~/.claude/plans/pasted-content-id-6600-read-claude-md-lovely-knuth.md`; a departure from it
goes under "Deviation from plan".

**Step 0: the live alias.** Found read-only. `rag_qa` named a generation of 7 fake points that
a run from this host published at 2026-10-26T19:45:33Z (STATUS.md, "Now"; caveat 43). The
maintainer points it back before S3-9's parity check. Every probe in this story uses
`:memory:` or a throwaway Qdrant, and the stack's drill a compose project of its own.

**What the plan found, checking the design against the tools as they are:**

- **Caddy 2.11.7 runs no active health checks for dynamic upstreams.** Its source says so at
  the tag (`healthchecks.go:46`). Q1, the maintainer: Caddy discovers the replicas, and
  liveness is the image's `HEALTHCHECK`. Verification's "Caddy's health check keeps both
  replicas" becomes: both replicas serve, and one killed costs no failed request.
- **`flush_interval -1` is not needed:** Caddy flushes every `text/event-stream` response at
  once (`streaming.go`). Its docs say `-1` keeps the backend request alive after the client
  leaves; the source at v2.11.7 does not, but nothing is gained by setting it.
- **`max_size 64KB` is 64,000 bytes** (go-humanize). The app's limit is 65,536, so `64KiB`.
- **Qdrant 1.19.2 treats an empty API key as no key,** with a warning only. So compose
  refuses an empty `RAG_QDRANT_API_KEY` (`:?`).
- **`UID` and `GID` misfire in `.env`:** bash prints "readonly variable" on every load, and
  zsh calls `setuid` (from a root shell it would switch users). So they are `RAG_UID` and
  `RAG_GID`.
- **`env_file: .env` would carry host-only settings into the app,** a `RAG_QDRANT_URL` that
  beats the overlay among them. The app gets an `environment:` allowlist instead.
- **`rag-serve` checks Qdrant and Ollama's `/api/tags` before it listens,** so CI's smoke run
  has a Qdrant service and a stub that lists `mistral:latest`.
- **`setup-buildx-action`'s BuildKit image is unpinned by default:** pinned by digest.
- **`caddy:2.11.7` resolves to a new digest,** `sha256:504a44d7…`. It is the same
  `caddy-docker` commit `9234f578` and the same `CADDY_VERSION`, rebuilt by docker-library on
  2026-10-21 over a newer base. Q2, the maintainer: adopt it, and note in DEC-24's table that
  an Official Image's tag pins the source, not the digest.
- **"https unless loopback" applies to the hosted fallback only:** Ollama is
  `http://ollama:11434` on compose's network.
- **CI already runs on Ubuntu 26.04;** Trivy v0.75.0's asset digest is still `c6e65abd…3f3f`;
  and no fingerprint part moves (`base_url` is a runtime key, the store's `url` unhashed).

| # | Decision |
| --- | --- |
| D1 | **The image:** four stages (uv, build, models, runtime), every base by digest, no `# syntax=` line. Install `uv sync --locked --no-dev --no-install-project`, then `--no-editable`, and fail unless torch is `+cpu` with no `nvidia-*`. The models are built from `config.yaml` into `/opt/hf`, readable by all. The runtime is offline and needs no apt: `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_PROGRESS_BARS=1`, `USER 65532` by default, a Python `HEALTHCHECK` on `/v1/health/live`, `rag-serve --host 0.0.0.0`. |
| D2 | **`.dockerignore` is an allowlist,** so `.env` and the corpus can never enter the context. |
| D3 | **The fallback extra is a build argument,** `RAG_IMAGE_EXTRAS`, off by default; CI builds and scans the default. |
| D4 | **`RAG_CONFIG_OVERLAY`:** deep-merged over the base before validation (mappings merge; lists, scalars and `null` replace), paths anchored to the base's folder, nothing loaded unless named. `config.docker.yaml` sets the Ollama entries' `base_url` and the store's `url`. |
| D5 | **Compose:** a `stack` network, `172.31.9.0/24`, dynamic addresses from `.128/25`, Caddy fixed at `.10`. **Qdrant** needs its key. **Ollama** 0.22.1, with a one-shot pull. **The app:** `init`, `user: "${RAG_UID}:${RAG_GID}"`, `read_only` with a tmpfs `/tmp`, `stop_grace_period: 30s`, no port, mounting `./var`, `./corpus` (read-only) and the overlay; its environment an allowlist, the metrics on 9464, `OTEL_EXPORTER_OTLP_ENDPOINT` from `.env`. The `observability` profile runs S3-7b's files. |
| D6 | **The Caddyfile:** HTTP/1.1 and 2 only; the site from `RAG_SITE_ADDRESS` (the internal CA for local names, ACME for a public one); `request_body max_size 64KiB`; `reverse_proxy` over `dynamic a app 8000`, `least_conn`, a refused connection tried on another replica. |
| D7 | **The deadline is a hard bound:** a qdrant-client middleware caps every request inside a deadline at `max(1 s, min(timeout_s, remaining))`; the bound is `deadline_s` + 1 s. |
| D8 | **The no-secrets rule** (breaking): key names normalised (case, `-`→`_`); credential names and suffixes refused at any depth (`api_key`, `apikey`, `authorization`, `proxy_authorization`, `token`, `password`, `secret`, and `_api_key`, `_apikey`, `_token`, `_password`, `_secret`); the fallback's `base_url` `https` unless loopback. Best-effort, by name. |
| D9 | **The Qdrant URL in a job's error stays:** an internal name in the stack, read by `ingest` keys only. |
| D10 | **The writer lock:** a `PermissionError` on `var/` or `ingest.lock` is `StateUnusableError`, exit 2, naming the file and the one-uid rule. |
| D11 | **`rag-serve`'s cleartext warning** names README's "Deployment". |
| D12 | **Signals:** 143 under `init`; `stop_grace_period` covers a dead collector. The checks are recorded. |
| D13 | **CI:** a `container` job (buildx and build-push by SHA, a smoke run read-only under another uid, Trivy by hash, image and repository scans); the `eval` Audit step; the compose check in `deploy-config`; a weekly run and `workflow_dispatch`; `scan-images` over the 8 third-party images, never required; every runner on `ubuntu-26.04`. |
| D14 | **`.trivyignore.yaml`:** statements and `expired_at` at most 90 days out. pypdf's entries end with caveat 37's exception. |
| D15 | **The lock:** the `langchain` and `pillow` moves only, tried in a scratch copy first. Anything else moving stops the story for the maintainer. |
| D16 | **Pins** by DEC-24's recipe, each with its check beside it. |
| D17 | **Tie tests** hold compose, `.env.example`, the Caddyfile, `prometheus.yml`, `config.yaml` and the app's limits together, and every image pinned by digest. |
| D18 | **Docs:** README's "Deployment"; the Quickstart and the upgrade note; ARCHITECTURE's notes; caveats 32, 33 and 39; CLAUDE.md's environment facts. |
| D19 | **Breaking:** the config rule (D8), and compose's Qdrant key, `RAG_UID` and `RAG_GID` (D5). |

**The backlog lines that lead with S3-9.**

- **Folded in:** the runner pin, the image's fallback extra, Pillow, the deadline bound, the
  loader's progress bar, the app's environment for S3-7b's files, the name-based rule, and the
  Qdrant URL in a job's error (kept).
- **Stay:** the body parsed before authentication (its trigger is unmet: Caddy caps the body,
  but has no rate limiter without a plugin), and the stale `stream_options` assertion (no
  check here runs `test_fallback_openai.py`).

**Nothing hashed moves:** `rag-eval check` stays 0, and the contexts IDENTICAL to S3-2's.

## Decisions from the pre-v1.0 review (maintainer, 2026-12-23)

The review below proposed eight things for this story. The first, qdrant-client's plain-text
warning, was already fixed: the drill had found it too. The maintainer took these four:

1. **Fixes: the small deploy batch and the fallback's tests are in.**
   - Qdrant's usage telemetry is off; every service's log is capped at 50 MB; README's alias
     runbook sends the key; README says what another model, CPU or GPU needs, and how to upgrade.
   - `tests/test_fallback_openai.py`'s stale `stream_options` assertion is fixed, and CI's `check`
     job runs the module with its extra, before the Audit step, which then sees the packages the
     image's fallback variant ships.
   - **`RagIngestFailed` (F-02) is not in this story.** It gets a fix PR of its own after S3-9 and
     before S3-12, as a v1.0 item on the board.
2. **Health: Caddy answers 404 for `/v1/health`** and passes `/v1/health/live`. README has the
   `docker compose exec app python -c …` command that reads readiness on the host, since an alert's
   description sends people to `/v1/health`.
3. **Ports: Caddy listens on `127.0.0.1`** until `RAG_BIND_ADDRESS` says otherwise. A public site
   needs both that and `RAG_SITE_ADDRESS`, or Let's Encrypt cannot reach Caddy; README and
   `.env.example` say so.
4. **Config: `config.yaml` is mounted read-only** over the image's copy, one file for the host and
   the stack. README says which edits need more than recreating the app: another embedder or
   reranker needs an image rebuild, and another llm a pull into the stack's Ollama.

The findings outside this story (F-01, F-03, F-05, F-06, F-09 and F-13) are on the board's backlog.

## Verification record (2026-10-28 to 2026-12-23)

The drill ran in the maintainer's two terminals as a compose project of its own (`-p rag-s3-9`),
with its own volumes, `var/`, ports and key; the live Qdrant was only read. Logs and recipes are in
`~/dev/rag-s3-9/`. The rows marked † ran on the final images (Caddy 2.11.9, Debian of
2026-12-18, OpenTelemetry 1.45.2); the others on the images of the first drill.

| # | Check | Result |
| --- | --- | --- |
| 1 | `uv run rag-eval check` † | exit 0, the six parts `ok`, every floor met |
| 2 | `rag-eval retrieval --contexts-out` † | 0.950 / 0.796 / 0.858; contexts IDENTICAL to S3-2's (`5a36e2f9…a074cbc`) |
| 3 | the hermetic suite, in four parts † | 1802 passed, 18 skipped, 5 xfailed; coverage 98%; the empty HF cache stayed empty |
| 4 | `tests/test_fallback_openai.py` with `--extra fallback` † | 7 passed |
| 5 | ruff, format, mypy, `uv lock --check`, `docker buildx build --check` † | clean |
| 6 | the lock against `main`'s † | 19 packages move, and no other: langchain's five, Pillow, filelock, the twelve OpenTelemetry packages. pypdf 6.19.0 |
| 7 | both Audit steps, as `ci.yml` has them † | exit 0, also with the fallback extra's packages |
| 8 | promtool, amtool, `caddy validate`, `docker compose config -q` † | clean, with the new images |
| 9 | Trivy: the image; the repository (secrets, misconfiguration); the eight third-party images † | exit 0 each, with the dated ignores |
| 10 | `docker build` † | torch `2.14.0+cpu`, no `nvidia-*`, 120 CA roots |
| 11 | TLS, no key, a key, a 70 kB body † | 200, 401, 200, 413 |
| 12 | an ingest job in the stack | exit 0, 3 documents, 1708 chunks, 94 s; then the host's `rag-ingest` on the same `var/`: "Nothing changed", no `PermissionError` |
| 13 | `rag-keys revoke` on the host | 401 from the stack within 5 s |
| 14 | a Host of its own; a spoofed `X-Forwarded-For`, through Caddy and direct | served; never believed |
| 15 | two replicas, one killed under load † | 40 of 40 requests 200; both served |
| 16 | one answer over HTTPS † | 176.4 s, first token at 151.9 s, 92 tokens (161.9 s in the first drill) |
| 17 | a client gone during the prefill, through Caddy † | "Answer cancelled" within milliseconds; Ollama closed its request with it |
| 18 | a question against a paused Qdrant | CLI 15.03 s. API 30.8 s, fixed, then 15.03 s |
| 19 | `docker compose stop app` † | 143 on both; without an init, 0 |
| 20 | a stop with a trace collector that never answers | 143 after about 10.2 s; a second SIGTERM changed nothing |
| 21 | the observability profile † | both replicas scraped, 41 of 41 rules `ok`, Alertmanager attached, Jaeger lists `rag-serve` |
| 22 | the app's log † | JSON on every line |
| 23 | the health block, in Caddy 2.11.9 before a stub † | 404 for 11 spellings and for POST and OPTIONS; `/v1/health/live` passes. The three that pass through (`;a`, `%20`, `%00`) match no route of the app. **Incomplete:** a stub could not show that the app answers `/v1/health%0a` ("Second review", 1) |
| 24 | the steps the four decisions affect, on the stack † | health 200 for liveness, 404 for five spellings of `/v1/health`, and README's command 200 on each replica; ports on 127.0.0.1, refused on the machine's network address; one `config.yaml` (the same SHA-256 on both sides, read-only), and an ingest "Nothing changed"; an embedder missing from the image, and an llm missing from Ollama, exit 2 each; the log caps on all eight running containers; Qdrant's telemetry off; JSON on every line; 143 twice |
| 25 | mutation sweeps, each after a passing control | 46 of 46, 6 of 6 and 6 of 6 earlier; 11 of 11 on the last tie tests |
| 26 | `gh pr checks` | with the PR |

## Discovered

- **The base image has no CA store.** hf-xet, which downloads the weights, failed the first build,
  and the hosted fallback's client would have failed every call. `SSL_CERT_FILE` names certifi's
  bundle, and the build fails with no roots.
- **The API read the alias outside the retrieval's deadline:** 30.8 s against a paused Qdrant. The
  read, and the reopen after a switch, now have a `deadline_s` each.
- **A library's Python warning printed as plain text** in the JSON log. `logging.captureWarnings`.
- **The lost months.** The drill stopped on 2026-10-30 and went on on 2026-12-23. By then the
  image ignores had expired (2026-12-01), and 44 new advisories had `main`'s own Audit step
  failing. So Caddy, Prometheus, Alertmanager, Jaeger and Debian were bumped, and 13 more locked
  packages.
- **The two scanners learn of an advisory on different days.** pip-audit knew pypdf's
  GHSA-vxwm-8m4v-3m2w on 2026-12-23, and Trivy's database gained it (CVE-2026-150312) only after the
  local scan, so the PR's first `container` run failed on it. It is one of caveat 37's nineteen; its
  Trivy entry was added. An ignore in `ci.yml` for a HIGH advisory needs its twin at once.
- **CVE-2026-97044 is reachable in Caddy, and no release fixes it:** CertMagic converts every
  client's TLS server name with the slow function. `.trivyignore.images.yaml` says so.
- **A killed replica stalls one request for about 4 s:** Caddy dials the dead address before it
  tries another. Nothing fails. `dial_timeout` would shorten it; not set.
- **An empty value counts:** Qdrant reads an empty key as none, so compose refuses one.
- **Recipe slips, for the next drill:** a value with a space in `.env` needs quotes
  (`.env.example` says so now); the network's gateway is the first address of `ip_range`
  (172.31.9.128), not `.1`; and a block pasted into both terminals voids a two-replica test.
- **A model missing from the image fails with a misleading message:** transformers says it cannot
  reach huggingface.co. README quotes it; the app's own error is unchanged.
- **The pre-v1.0 review sat in this file for five weeks before it was read:** the drill's notes, kept
  outside the repository, did not name it.

## Deviation from plan

**Scope lines the plan reversed** (the review's list). As built:

- `.dockerignore` is an allowlist, not a list of exclusions;
- the app gets an `environment:` allowlist, not `env_file: .env`;
- the uid is `RAG_UID:RAG_GID`, not `${UID}:${GID}`;
- the Caddyfile has no `tls internal`: Caddy picks its own CA for a local name by itself;
- no `flush_interval`; and the body limit is `64KiB`, not `64KB`;
- Caddy runs no health check: liveness is the image's `HEALTHCHECK` (Q1).

**Against the plan itself:**

- **D1:** the image also carries a CA bundle, certifi's.
- **D7:** the API's alias read needed a deadline of its own; and capping httpx's timeouts was no hard
  bound, so a network backend holds the whole request to one end ("First review").
- **D14:** the third-party images' ignores are a file of their own, with an expiry about a month out,
  not 90 days (maintainer).
- **D15:** the lock moved 13 packages beyond the two named moves, and transformers' advisory is
  ignored though a fix exists, the policy's second exception (maintainer, 2026-12-23).
- **D16:** Debian's build was 5 days old when pinned (maintainer). Its amd64 manifest is the one
  committed in `docker-debian-artifacts` at `487d9833`, which Docker's official-images names.
- **D13:** the smoke run sends a placeholder Qdrant key; and the `check` job runs the fallback's tests.
- **D6, D5:** the health block, `RAG_BIND_ADDRESS`, the mounted `config.yaml`, the log caps and
  Qdrant's telemetry (the four decisions above). Qdrant's web UI is off too (maintainer).
- **More commits than nine:** the drill's two fixes, the bumps and the review's decisions.
- **Model:** the close-out, from 2026-12-23, ran on Opus 5.6.

## First review (2026-12-23, Opus 5.6, on `b852358`)

No blocker. Three findings, each reproduced by a test that failed on `b852358`, then fixed:

1. **The deadline was no hard bound.** httpx's timeouts are per phase, and the read's starts again
   with each piece received: a slow connection left the read a full timeout more, and an answer sent a
   byte at a time held the retrieval lock for as long as it lasted. The middleware now sets one end
   for the whole request, and `vectorstore._BoundedBackend`, under httpx's pools, holds each socket
   operation to it. A host's addresses share what is left. Not covered: a host name's lookup, which
   takes no timeout. `httpcore` is now a declared dependency; no locked version moved. httpx has no
   public way to name a backend, so this uses its private `_pool`, and a release that renames it
   fails at the first `connect`.
2. **A full thread pool made a healthy Qdrant look down.** The alias read's budget started before a
   worker thread was free, so the wait counted against Qdrant. It starts in the thread now.
3. **A plain `up` dropped the second replica.** `--scale app=2` holds for one command, and README's
   upgrade steps do not repeat it. The count is `RAG_APP_REPLICAS` in `.env`, 1 unless set.

**Run after the fixes:** the hermetic suite; ruff, format, mypy, `uv lock --check`; `rag-eval check`,
exit 0; the `qdrant_server` tests on a throwaway Qdrant, 11 passed; `docker compose config`, one
replica by default and two when set. Eight mutants of the new code: seven caught, and an assertion
added for the eighth. **Not run again:** the image build, left to CI's `container` job, and the drill
on the live stack.

## Second review (2026-12-23 and 24, Opus 5.6, on `9b2f701`)

The risky parts only: exposure, secrets, the upgrade, concurrency and the supply chain. It ran on a
throwaway stack with two replicas, the branch's `src` mounted over a local image and a stub for
Ollama; the live alias was only read. No blocker. Six findings, all fixed on the PR:

1. **`/v1/health%0a` got past Caddy's readiness block,** with no key. Starlette's route ends in `$`,
   which also matches before a final newline, and Caddy's exact paths did not list that spelling.
   Caddy now refuses `/v1/health*` and passes `/v1/health/live` alone.
2. **A malformed key was printed whole.** A Qdrant key with a stray space or newline came back in the
   HTTP client's error (`Illegal header value b'…'`), on the terminal and in the container's log; so
   on `main` too. `RAG_QDRANT_API_KEY` and `RAG_FALLBACK_API_KEY` are now checked as
   `RAG_API_TOKEN` was, and never repeated.
3. **A secret changed in `.env` could change nothing:** compose prefers the shell's variables, and
   README has the shell load `.env`, so a replaced token went on working. README says to load it again.
4. **`.dockerignore` let all of `src/` in,** and the wheel takes any file in the package's folder, a
   stray `.env` included. Only Python files and `py.typed` pass now.
5. **README's 16 s for a hung Qdrant** is per step: an alias read of 9 s, then a hung search, took
   24.0 s and ended as an `error` event, not a `503`. README corrected; the code stands.
6. **The stack's subnet is inside AWS's default VPC range.** README says what to change together.

**What held:** a spoofed `X-Forwarded-For`; a keyless volume recreated with a key, its data and alias
kept; an empty or missing `.env` refused; an answer sent a byte at a time, 37.3 s on `main` and 3.3 s
here under a 3 s deadline; the writer lock between host and container, both ways; a SIGTERM in an
ingest, before and after its new generation existed (143, the alias unmoved, the next run cleaned
up); the action SHAs, the image digests and Trivy's hash; a fresh scan of the eight images. The
ignores' reasons were read against Caddy's source, Qdrant's binary, the image and pypdf; Ollama's and
the observability images' were not checked one by one.

**Run after the fixes:** the hermetic suite, 1818 passed, 18 skipped, 5 xfailed, coverage 98%; the
`qdrant_server` tests on a throwaway Qdrant, 11 passed; ruff, format, mypy, `uv lock --check`;
`rag-eval check`, exit 0. The new tests fail on `9b2f701`. On the stack, no spelling tried reached
readiness, and README's steps replaced a token. **Not run again:** the image build, left to CI's
`container` job; its context was built, and the wheel made from it holds the same files as before.

## Pre-v1.0 review (2026-11-15, Fable 5.2, on the uncommitted tree)

The one deep review of the whole project before v1.0, read-only, with this story's working
tree as its riskiest part. **It is not one of this story's two reviews:** those still run once
the story is finished. The full report, with every finding's evidence, the SRS traceability
table and the edits proposed for S3-10 to S3-12, is `~/dev/rag-fable-review/REVIEW.md`; its
probes and logs are in `~/dev/rag-fable-review/scratch/`. Nothing below is decided: each line
is a proposal, and the maintainer chooses what this story takes.

**No blocker.** What held, on this tree:

- **The suite,** on a scratch copy with the repository's environment: 1791 passed, 20 skipped,
  5 xfailed. The `qdrant_server` tests against a throwaway Qdrant on 16333: 11 passed, nothing
  left behind.
- **34 mutants, all caught,** after a green control: the store's recovery, ties and deadline
  floor (D7), the keys, scopes and limits, the forwarded-address trust, the job records, the
  breaker, the answer's routing, the no-secrets rule and the fallback's address (D8), the
  overlay's merge (D4), the writer lock's `PermissionError` (D10), the allowlist.
- **The image,** built under a scratch tag: `torch 2.14.0+cpu`, no `nvidia-*`, no development
  tool; healthy when run read-only as uid 1001 with no network of its own; exit 143 in 0.2 s
  under an init, with uvicorn's shutdown lines logged.
- **A keys file that does not exist fails closed:** 401 with no key, 503 with any bearer,
  readiness 503 naming no path, liveness 200.
- **A spoofed `X-Forwarded-For` is ignored:** 12 failed tries from one untrusted address, each
  with another header, got 429 from the ninth.
- **The plan's four claims about Caddy hold in its source at `v2.11.7`:** an untrusted client's
  `X-Forwarded-For` is replaced (`reverseproxy.go:981-995`), no active health check runs over
  dynamic upstreams (`healthchecks.go:46`), `text/event-stream` is flushed at once
  (`streaming.go:282-285`), and a request that is not a GET is retried only on a dial error
  (`reverseproxy.go:1425-1427`).
- **Trivy's sha256 in `ci.yml`** equals GitHub's asset digest for the immutable v0.75.0
  release. Ruleset 25561360 is active, strict, with no bypass, and requires `check`,
  `deploy-config` and `eval-retrieval`.

**Proposed for this story** (the report's numbers):

1. **F-07, low: qdrant-client's warning prints as plain text.** With `RAG_QDRANT_API_KEY` set
   and an `http://` URL, each `connect()` prints "UserWarning: Api key is used with an insecure
   connection." outside logging (`qdrant_remote.py:154-160`, localhost included). Compose
   always sets the key, so the app's log is not all JSON, twice per start and again for each
   ingest job; and every host command prints it once the shell has loaded `.env`, as the
   Quickstart has it. CI's smoke run asserts that every line is JSON, but sets no key.
   `logging.captureWarnings(True)` in `configure_logging`, and the key in the smoke run.
2. **F-08, low: Qdrant's usage telemetry is on.** `telemetry_disabled: false` is its default at
   `v1.19.2`, and compose leaves it. `QDRANT__TELEMETRY_DISABLED: "true"`.
3. **F-10, low: README's "Pointing the alias at a generation"** gives its three `curl` lines no
   `api-key` header, which this story's Qdrant requires: 401 during an incident.
4. **F-11, low: what "Deployment" does not say.**
   - No service caps its log (`logging:` options), and the image's health check alone writes
     an access line every 15 s per replica.
   - `ollama-pull` names `mistral`, so an overlay that selects `phi3` starts an app that exits
     2 in a restart loop; and every llm entry's `num_thread: 10` is this laptop's core count.
   - No GPU stanza for the stack's Ollama, and no `OLLAMA_KEEP_ALIVE`: the model unloads
     after 5 idle minutes.
   - How to upgrade the stack, and when a re-ingest follows.
5. **F-12, low, a decision:** `GET /v1/health` answers anyone through Caddy, with the
   generation's name, the document count and each breaker's state. Keep it, or let only
   `/v1/health/live` through.
6. **F-14, low, two decisions:** Caddy publishes 80 and 443 on every interface while the
   default site is `localhost`; and `config.yaml` exists twice, the host's and the image's
   copy, which can drift (mounting it read-only over the baked one leaves one).
7. **F-02, medium, if it rides here: `RagIngestFailed` stays silent for a job a crash
   abandoned when the replica is recreated.** The count is made at start-up (S3-8's second
   review), but the rule reads an increase, and a new series starts at 1. promtool, on the
   committed rules: silent for a recreated replica, and for the same one after exactly one
   earlier failure. `process_start_time_seconds` is exported; the rule can read it.
8. **F-04, medium, if it rides here: `tests/test_fallback_openai.py` runs in no CI job,** and
   the board records its `stream_options` assertion as failing since S3-7. This story builds
   the fallback's image variant. Fix the line, and run the module with `--extra fallback`.

**For close-out:** the Scope above still asks for what the Plan reversed (a denylist
`.dockerignore`, `env_file`, `${UID}:${GID}`, `tls internal`, `flush_interval -1`, `64KB`, a
Caddy health check). "Deviation from plan" should name each.

**Found, and outside this story** (the report has each; none is on the board yet):

- **F-01, medium:** the last documents can never be removed from the index. An empty corpus
  exits 1 and leaves them served.
- **F-03, medium:** the repository is public and says MIT, with no `LICENSE` file.
- **F-05, medium:** one failed answer pages a quiet host, so the alerts cannot take a real
  receiver; the backlog has the line, and no story owns it.
- **F-06, medium:** S3-12 is three stories in one.
- **F-09, low:** S3-10's Verification aims the server tests at port 6333, the live Qdrant.
- **F-13, low:** in the suite, only the `connect` patch stands between a store and the live
  index.

**Not covered by the review:** the stack end to end, a live Caddy, cancellation through the
proxy, two live replicas, the observability profile, the hosted fallback against a provider,
and the pins' provenance beyond Trivy's hash. This story's own Verification still owes each.
