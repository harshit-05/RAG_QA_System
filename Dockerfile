# The rag_qa image (ARCHITECTURE.md §3.1, DEC-24, S3-9): rag-serve with CPU torch, its two
# models baked in, and nothing fetched at run time. compose.yaml builds and runs it; README,
# "Deployment".
#
# Every base image is pinned by its index digest, each checked as DEC-24's table says (S3-9,
# 2026-10-27; Debian's again on 2026-12-23). A tag can be moved; a digest cannot. There is no
# `# syntax=` line, so the builder's own Dockerfile frontend parses this file rather than one
# more image pulled by tag.
#
#   ghcr.io/astral-sh/uv:0.11.8   the same digest on Docker Hub (astral/uv); GitHub's
#                                 attestation, signed by build-docker.yml on main (0e961dd9)
#   debian:trixie-slim            a moving tag, bumped deliberately. trixie-20261218-slim: its
#                                 amd64 manifest is the one committed in docker-debian-artifacts
#                                 487d9833, which official-images' library/debian names; the same
#                                 digest on mirror.gcr.io. 5 days old when pinned, for the fixes
#                                 in OpenSSL, glibc and zstd (the maintainer's call)
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.8@sha256:3b7b60a81d3c57ef471703e5c83fd4aaa33abcd403596fb22ab07db85ae91347
ARG DEBIAN_IMAGE=debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979

FROM ${UV_IMAGE} AS uv

# ---- build: the locked environment, with the project installed, never editable --------------
FROM ${DEBIAN_IMAGE} AS build
COPY --from=uv /uv /bin/uv
# The uv-managed CPython that development and CI use (.python-version, CLAUDE.md), and no
# other: uv checks its download against the sha256 it carries. Bytecode is compiled here, since
# the runtime's filesystem is read-only.
ENV UV_PYTHON=3.12.13 \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /app
# Extras to install: empty, or fallback for the hosted fallback (DEC-21). compose passes
# RAG_IMAGE_EXTRAS.
ARG EXTRAS=""
COPY .python-version pyproject.toml uv.lock ./
# --no-dev keeps the default `cpu` group, so torch comes from PyTorch's CPU index. Never
# --no-default-groups, nor `pip install .`: both would install CUDA torch from PyPI, GBs of it
# (CLAUDE.md, DEC-12). The dependencies first, so a change to src/ reuses this layer.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install 3.12.13 \
 && uv sync --locked --no-dev --no-install-project ${EXTRAS:+--extra "$EXTRAS"}
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable ${EXTRAS:+--extra "$EXTRAS"}
# The build fails unless torch is the CPU build and no nvidia-* distribution came with it.
RUN /app/.venv/bin/python -c "import importlib.metadata as m, sys; \
v = m.version('torch'); \
gpu = sorted(n for d in m.distributions() if (n := d.metadata['Name'] or '').lower().startswith('nvidia')); \
print('torch', v, 'nvidia', gpu or 'none'); \
sys.exit(0 if v.endswith('+cpu') and not gpu else 'torch must be the +cpu build, with no nvidia-* package')"

# ---- models: the embedder and the reranker config.yaml names, as CI's warm-up builds them ----
FROM build AS models
# The base has no CA store (no ca-certificates, and no apt here), and hf-xet, which fetches the
# weights, trusts only the system's: without one it cannot even build its client ("No CA
# certificates were loaded from the system", S3-9's drill). certifi's bundle, locked in uv.lock,
# stands in. Not in build: uv would read it before the environment holding it exists.
ENV HF_HOME=/opt/hf \
    SSL_CERT_FILE=/app/.venv/lib/python3.12/site-packages/certifi/cacert.pem
COPY config.yaml ./
RUN /app/.venv/bin/python -c "from rag_qa.components import build_embedder, build_reranker; \
from rag_qa.config import load_config; \
config = load_config(); build_embedder(config); build_reranker(config)" \
 && chmod -R a+rX /opt/hf

# ---- runtime: offline, read-only, any non-root uid ------------------------------------------
FROM ${DEBIAN_IMAGE} AS runtime
COPY --from=build /opt/python /opt/python
COPY --from=build /app/.venv /app/.venv
COPY --from=models /opt/hf /opt/hf
COPY config.yaml /app/config.yaml
WORKDIR /app
# HF_HUB_OFFLINE: the models are here, and nothing is fetched. HF_HUB_DISABLE_PROGRESS_BARS:
# a container's stderr is no terminal, so the logs are JSON lines, and the loader's progress
# bar would print between them; huggingface_hub reads it at import, so it is set here, not in
# code (S3-7's first review). HF_HUB_VERBOSITY, for the same reason: offline, huggingface_hub 2.x
# warns about each cached model through a handler of its own. Python writes no bytecode: it was compiled at build.
# SSL_CERT_FILE: the system CA store, which the base lacks. openai, the hosted fallback's client,
# trusts only the system's (httpx2, through truststore), so without it every call to the
# provider fails verification. httpx and requests read certifi itself, the same bundle.
ENV PATH=/app/.venv/bin:$PATH \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    HF_HUB_VERBOSITY=error \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SSL_CERT_FILE=/app/.venv/lib/python3.12/site-packages/certifi/cacert.pem
# The build fails unless Python's default TLS context, which truststore loads, has CA roots.
RUN /app/.venv/bin/python -c "import ssl, sys; \
n = ssl.create_default_context().cert_store_stats()['x509_ca']; \
print('CA roots', n); \
sys.exit(0 if n else 'no CA roots: SSL_CERT_FILE must name a bundle')"
# Any non-root uid runs it: compose gives it the host user's (RAG_UID:RAG_GID), so that the
# app and the host's CLI share var/ (caveat 33). The models and the environment are readable by
# all, and nothing is written outside var/, which is mounted, and /tmp.
USER 65532:65532
EXPOSE 8000
# Liveness, which needs no key and no index (DEC-23). It follows RAG_API_PORT, not --port.
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/v1/health/live' % os.environ.get('RAG_API_PORT', '8000'), timeout=4)"]
# Beyond loopback, rag-serve needs a key or a token (DEC-18, DEC-23), which compose names.
ENTRYPOINT ["rag-serve"]
CMD ["--host", "0.0.0.0"]
