# RAG_QA_System

A local, config-driven question-answering engine over your own documents. It uses
retrieval-augmented generation: your files are split into chunks and embedded into a
vector index, and at question time the most relevant chunks go to a local LLM, which
answers from them and cites its sources.

Everything runs on your machine. There are no API keys, your documents never leave the
host, and no GPU is required.

**Status: v0.3 (Phase 2).** Ingestion, the interactive CLI and an HTTP API with streamed
answers work end to end. Ingestion embeds only what changed, retrieved chunks are
reranked by a cross-encoder, and two evaluation gates in CI hold retrieval and answer
quality to measured floors. A production vector store, hybrid search, tracing and
containers come next; see the [roadmap](#roadmap). On `main` since v0.3, the index lives
in a Qdrant server: see [Upgrading from v0.3](#upgrading-from-v03).

## How it works

```text
corpus/   --rag-ingest-->  chunks --MiniLM embeddings-->  Qdrant collection (a local container)
question  --rag-query--->  20 nearest chunks --reranker--> best 5 --> local LLM via Ollama --> streamed answer + sources
```

`rag-serve` answers the same way over HTTP, and `rag-eval` measures retrieval and answers
against a hand-checked set of questions.

| Piece | Default | Alternatives in `config.yaml` |
| --- | --- | --- |
| Loaders | PDF, DOCX, TXT, Markdown, chosen by file extension | add an extension in `pipeline.ingestion.loaders` |
| Chunking | 1,000 characters, 150 overlap | — |
| Embeddings | `all-MiniLM-L6-v2` on CPU | multilingual model; GPU variants |
| Vector store | Qdrant server, exact search; each index version a collection behind an alias | another server or collection: `RAG_QDRANT_URL`, `RAG_QDRANT_COLLECTION` |
| Retrieval | dense: the 20 chunks nearest the question's embedding | hybrid: BM25 keyword search fused with it, measured but not yet on (below) |
| Reranker | `ms-marco-MiniLM-L-6-v2` cross-encoder on CPU: rescores 20 candidates, keeps 5 | off (the 5 nearest chunks); GPU variant |
| LLM | `mistral` via Ollama | `phi3` (low memory), `qwen2:7b` |

## Requirements

- Linux (developed and tested on Arch Linux)
- [uv](https://docs.astral.sh/uv/), which also installs the pinned Python 3.12
- [Ollama](https://ollama.com), running locally, with a model pulled
- [Docker](https://docs.docker.com/engine/install/) with Compose, to run Qdrant, the vector
  store. Without Docker, Qdrant's static binary from its
  [releases](https://github.com/qdrant/qdrant/releases) works too: run it on
  `127.0.0.1:6333`
- About 6 GB of free RAM for `mistral`, or about 3 GB for the `phi3` fallback
- Network access on the first run, to download the embedding model and the reranker
  (about 90 MB each)

## Quickstart

```bash
git clone https://github.com/harshit-05/RAG_QA_System.git
cd RAG_QA_System
uv sync                      # builds .venv from the lockfile, with CPU-only PyTorch
ollama pull mistral          # or: ollama pull phi3  (see Configuration)
cp .env.example .env         # set RAG_UID, RAG_GID and RAG_QDRANT_API_KEY in it (Deployment)
docker compose up -d qdrant  # the vector store, on 127.0.0.1:6333; it restarts with Docker
curl -s 127.0.0.1:6333/readyz   # "all shards are ready"
set -a; . ./.env; set +a     # the commands send Qdrant's key, from RAG_QDRANT_API_KEY

# put your PDF / DOCX / TXT / MD files in corpus/ (subfolders too), then:
uv run rag-ingest            # builds the index in Qdrant
uv run rag-query             # ask questions; Ctrl-C stops an answer, 'exit' quits
```

The index lives in Qdrant's Docker volume, `qdrant-storage`: `docker compose down` keeps
it, and `docker compose down -v` deletes it, after which `rag-ingest` builds it again.
Every command checks Qdrant first. If it cannot be reached, the command stops at once with
exit 2 and `Is Qdrant running? docker compose up -d qdrant`.

Every command (`rag-ingest`, `rag-query`, `rag-serve` and `rag-eval`'s subcommands) takes
`--config PATH` to use another config file, and `--help`, which also lists its exit codes.
`rag-ingest` exits 0 when the index matches the corpus, 1 when something could not be
read (it names what failed, and a document indexed before keeps its previous version),
and 2 when it cannot start: for example, an invalid config, a corpus folder that is
missing or cannot be read, another `rag-ingest` already running, or Qdrant unreachable.

A session looks like this. The answer streams in as it is generated:

```text
Question: How does the YOLOv8 system detect crowds and threats?

Answer:
The YOLOv8 system detects crowds and threats through object detection and anomaly
recognition. It is trained to identify people in high-resolution video streams, count
them, and track their movement across frames. [...]

Sources:
  [1] Batch22_SmartSurveillanceSystemsUsingYOLOv8...pdf, p. 10
  [2] Batch22_SmartSurveillanceSystemsUsingYOLOv8...pdf, p. 3
```

To answer from some documents only, name each with `--source`, by its path relative to
`corpus/`, as `GET /v1/documents` lists it; repeat it for several:

```bash
uv run rag-query --source 2412.14140v2.pdf --source notes/meeting.md
```

A name the index does not hold stops the start with exit 2, and the nearest name it does
hold.

**Hybrid retrieval** is built and measured, but not yet switched on. The embedding finds
chunks that mean what the question means, and can miss a name, an acronym or a number;
BM25 finds the chunks that share the question's words. A hybrid retriever runs both
searches and fuses their rankings (reciprocal rank fusion), before the reranker. On the
golden set it finds the one passage dense retrieval misses, and loses none (`config.yaml`,
the `hybrid` retriever's comment, has the table). It is set by two lines,
`pipeline.query.retriever: components.retrievers.hybrid` and
`pipeline.ingestion.sparse_encoder: components.sparse_encoders.bm25`; the next `rag-ingest`
then rebuilds the index with the BM25 vectors. v1.0's tier-2 run decides whether it ships
on.

Expect slow answers on CPU. In the v0.3 end-to-end run on a laptop CPU, `mistral`'s first
words came after about 155 seconds, most of it the model reading the prompt, and the
answer was complete at about 175 seconds. The answer streams in as it is generated.
`phi3` is much faster, answering in well under a minute, at some cost in answer quality.

### Upgrading from v0.3

The index has moved from a FAISS folder to a Qdrant server. Answers do not change: for
all 25 questions of the golden set, retrieval gives the same chunks in the same order as
before. What needs something from you:

1. **Start Qdrant, then re-ingest once.** `docker compose up -d qdrant`, then
   `uv run rag-ingest`: it builds the index in Qdrant, which takes about two minutes for the
   sample corpus. Once `rag-query` answers, delete the old folder, `vectorstore/`. Nothing
   reads it any more, and while it is there, `rag-query` mentions it when it finds no index.
2. **Edit your `config.yaml`, if you keep your own.** In `paths`, replace `vector_store:`
   with `state: var` (the folder for the writer lock). Then copy the
   `components.vector_stores` block and the `pipeline.vector_store` line from this
   release's `config.yaml`. A config that still has `paths.vector_store` stops loading, and
   says how to fix it.
3. **Scratch indexes are collection names now.** Where you set `RAG_VECTOR_STORE_PATH` for a
   scratch index, set `RAG_QDRANT_COLLECTION` to a name of your own instead, for example
   `RAG_QDRANT_COLLECTION=scratch_1` (lowercase letters, digits and `_`). Every command
   refuses to start while `RAG_VECTOR_STORE_PATH` is set, so an old script cannot write to
   the real index by mistake.
4. **A retriever takes `k` only, and the hybrid settings.** `components.retrievers` entries
   may set `search_kwargs.k`, `search_type` only as `similarity`, and, new in 1.0, hybrid
   retrieval's `mode: hybrid` with its `prefetch` and `rrf_k`. Other options were FAISS's
   and are refused at load.
5. **Exit 2 also means Qdrant could not be used**, for every command that reads or writes
   the index: `rag-ingest`, `rag-query`, `rag-serve`, `rag-eval retrieval` and
   `rag-eval generate`. `rag-eval check` and `score` never touch it.
6. **The HTTP API limits its callers** ([Access](#access)). Every route but the health probes
   takes `RAG_API_RATE_LIMIT` requests a minute (60) per key, or per address on a loopback
   server with none, so a script polling a job faster than once a second gets `429` with
   `Retry-After`. A body over 64 KiB gets `413`. `X-Forwarded-For` is believed only from
   `RAG_API_TRUSTED_PROXIES`, never from loopback by default. `RAG_API_TOKEN` keeps working;
   `rag-keys` makes named keys beside it.
7. **Qdrant wants an API key, and compose wants `.env`.** Every compose command reads the
   whole of `compose.yaml`, which needs `RAG_UID`, `RAG_GID` and `RAG_QDRANT_API_KEY` from
   `.env`, the last never empty ([Deployment](#deployment)). The next `docker compose up -d
   qdrant` recreates the container with the key, and the index in its volume is kept. From
   then on, load `.env` in the shell before any command (`set -a; . ./.env; set +a`), and
   pass `-H "api-key: $RAG_QDRANT_API_KEY"` to a `curl` of Qdrant's API; `/readyz` needs none.
8. **The config refuses more names for a secret.** Besides `api_key`, a component key named
   like any credential is refused at load, and a hosted fallback must be `https`
   ([Configuration](#configuration)).

### Upgrading from v0.2

Five changes since v0.2 need something from you. The first two apply to every v0.2 user.
These are v0.3's: on `main`, the index also moved to Qdrant, so a v0.2 user does
[Upgrading from v0.3](#upgrading-from-v03) as well, and step 1's `vectorstore/db_faiss.v02-*`
folder is no longer made: re-ingest into Qdrant, and delete the old `vectorstore/`.

1. **Re-ingest once.** An index now carries a manifest recording what is in it and which
   embedder made it. v0.2 indexes have none, so `rag-query` and `rag-eval` refuse them,
   exiting 2 with "re-run rag-ingest". Run `uv run rag-ingest` once: it rebuilds the index
   (about two minutes for the sample corpus) and keeps the old one beside it as
   `vectorstore/db_faiss.v02-<timestamp>`. Delete that folder once the new index works.
   Each chunk now records its corpus-relative `source`, with `source_sha256` and
   `ingested_at`.
2. **Replace the reranker entry in your `config.yaml`.** A `_target_` under
   `langchain_classic.` or `langchain_community.` is now refused, so a config that still
   has v0.2's `components.rerankers.cross_encoder` entry no longer loads. Delete that
   entry. The reranker is now our own cross-encoder: to switch it on, copy the `rerankers`
   block and the two reranker lines of `pipeline.query` from this release's `config.yaml`:

   ```yaml
   reranker: components.rerankers.ms_marco_minilm_cpu
   reranker_candidates: 20      # at least the entry's top_n
   ```

3. **The prompt's placeholders are checked**, if you edited the prompt. `{context}` and
   `{question}` must both be in the `human` turn, `{context}` must not be in the `system`
   turn, and no other `{placeholder}` may appear anywhere; write a literal brace doubled,
   `{{` or `}}`. A prompt that breaks a rule stops the config loading, naming the problem.
   The shipped prompt passes.
4. **`trust_remote_code` is refused.** A config that sets it to a true value anywhere
   under `components` no longer loads. Remove the key or set it to false: a model that
   needs to run its own code is not supported.
5. **`rag-ingest` exits 2 for a corpus folder it cannot read**, where it exited 1. It also
   exits 2 while another ingestion runs, or when something that is not an index sits at
   the index path. Its failure lines now say "N item(s)" where they said "N file(s)", and
   summary lines with a zero count are left out. Update any script that matches the old
   codes or wording.

### GPU embeddings (Colab / Kaggle)

A plain `uv sync` installs CPU-only PyTorch, and nothing here needs a GPU. For bulk
re-embedding on a CUDA machine, install the CUDA variant instead:

```bash
uv sync --no-group cpu --group cuda   # CUDA 13 build of torch; needs a recent NVIDIA driver
```

Then point `pipeline.ingestion.embedder` in `config.yaml` at a `_cuda` entry, for
example `components.embedders.minilm_cuda`, and re-embed everything on the GPU with
`rag-ingest --rebuild`. A `_cuda` entry and its `_cpu` twin count as the same embedder,
so the index works with either afterwards. From here on, run every command with
`--no-sync`:

```bash
uv run --no-sync rag-ingest --rebuild
uv run --no-sync rag-query
```

A plain `uv run` first syncs the environment to the default groups, which puts CPU
torch back, and the `_cuda` embedder then fails with "Torch not compiled with CUDA
enabled". In a shell session, `export UV_NO_SYNC=1` does the same for every
command. In a Colab or Kaggle notebook, use `%env UV_NO_SYNC=1`, because each `!`
line runs in a fresh shell and forgets an `export`.

Three things to avoid:

- **Asking for both variants at once.** `uv sync --group cuda` is refused,
  because `cpu` is already on by default.
- **`uv sync --no-default-groups`.** With no variant selected, torch arrives from
  PyPI as the CUDA build, with several GB of `nvidia-*` wheels, without a
  word. CI fails if the installed torch is not the CPU build.
- **`pip install .` or `uv pip install .`.** These ignore dependency groups, so
  they hit the same trap. Install with `uv sync`, or with `uv export` for a
  requirements file; both honour the groups.

## HTTP API

`rag-serve` makes the same pipeline callable over HTTP. Answers stream as Server-Sent
Events, and ingestion runs as a background job.

```bash
uv run rag-serve                       # http://127.0.0.1:8000; --host, --port, --config
```

It checks that Qdrant and Ollama answer, then loads the models, which takes a few seconds.
It starts without an index too: it then reports not-ready until an ingest builds one. If
Qdrant goes away while it runs, it reports not-ready (503) rather than failing, and serves
again once Qdrant is back. With a [hosted fallback](#hosted-fallback) set, it starts with
Ollama down too, and the fallback answers until Ollama is back.

| Method and path | Does |
| --- | --- |
| `POST /v1/query` `{"question": "..."}` | streams an answer: `sources`, then `token`…, then `done` (or `error`); an optional `"sources": [...]` limits it to those documents |
| `POST /v1/ingest` `{"rebuild": false}` | starts an ingest job, as `rag-ingest` (`--rebuild` with `true`); 202 with its `job_id` |
| `GET /v1/ingest/{job_id}` | the job, whichever replica runs it: `status`, `rag-ingest`'s `exit_code`, the `report` and the `log`; `abandoned` when the server running it died first |
| `GET /v1/documents` | what the index holds, from its manifest |
| `GET /v1/health` | 200 when an index is served and Ollama answers, or the hosted fallback can answer in its place, and the keys file, if one is set, can be used; 503, saying what is missing. `breakers` reports each dependency's circuit breaker. Never rate-limited, and Qdrant and Ollama are each asked at most once per 5 s |
| `GET /v1/health/live` | 200 while the process runs |
| `GET /docs`, `/openapi.json` | the docs and the schema, to read: a browser's "Try it out" POST sends `Origin` and gets `403` |

```bash
curl -N -X POST localhost:8000/v1/query -H 'content-type: application/json' \
     -d '{"question": "How does the YOLOv8 system detect crowds and threats?"}'
```

`-N` turns off curl's buffering, so events print as they arrive. From a run on this
host's CPU (file names shortened, and four of the five sources left out). That run predates
the token counts, so the two in `done` are illustrative:

```text
event: sources
data: {"sources": [{"n": 1, "citation": "Batch22_...pdf, p. 10", "source": "Batch22_...pdf", "page": "10", "score": 8.016295433044434}, ...]}

: ping

event: token
data: {"text": " The"}

event: token
data: {"text": " YO"}

event: done
data: {"ttft_ms": 157033.62593899964, "total_ms": 176273.471257, "model": "components.llms.mistral_ollama", "input_tokens": 1302, "output_tokens": 87}
```

`sources` comes first, after about a second of retrieval. While the model reads the prompt
(minutes on CPU; 157 s above), the stream carries a `: ping` comment every 15 seconds.
Each `token` is a chunk of the answer, and `done`'s `model` names the config entry of the
model that answered: the hosted fallback's, when it answered. `input_tokens` and
`output_tokens` are the model server's own counts, `null` when it reports none. A stream
that ends with neither `done` nor `error` was cut off.

To answer from some documents only, list them in `sources`, by their paths relative to
the corpus, as `GET /v1/documents` names them (50 at most):

```bash
curl -sN -X POST localhost:8000/v1/query -H 'content-type: application/json' \
     -d '{"question": "What is GLIDER?", "sources": ["2412.14140v2.pdf"]}'
```

A name the index does not hold is refused with `422`, which names it, before any answer
starts.

An ingest job, then its result:

```bash
curl -s -X POST localhost:8000/v1/ingest -H 'content-type: application/json' -d '{"rebuild": false}'
# {"job_id":"a5a336a2…","status":"queued"}
curl -s localhost:8000/v1/ingest/a5a336a2…    # status, exit_code, report and log, when done
curl -s localhost:8000/v1/documents           # what the index now holds
```

How it behaves:

- **One answer at a time.** A question that arrives while another is being answered gets
  `503` with `Retry-After`, rather than waiting in a queue for minutes.
  `RAG_API_MAX_CONCURRENT` raises the limit.
- **A dependency that is down gets a fast refusal.** Every call to Qdrant and Ollama has a
  timeout; Ollama's are 5 s to connect and 600 s to read, which outlasts a prompt
  evaluation on CPU. A Qdrant request that gets no answer, or a 5xx, is tried up to three
  times, and a connection to Ollama that fails before the first token, twice. After three
  failed attempts in a row, a service's circuit breaker opens for 30 s: a question then gets
  `503` with `Retry-After` at once, before any event, and the first question after the wait
  tries the service again. `GET /v1/health` reports each breaker:

  ```json
  "breakers": {"qdrant": {"state": "closed", "retry_after_s": null},
               "llm": {"state": "open", "retry_after_s": 18}}
  ```

  With a hosted fallback set, an open breaker on Ollama refuses nothing: the fallback
  answers, and `breakers` lists its own breaker too.
- **Leaving stops the answer.** Closing the connection (Ctrl-C on `curl`) stops
  generation, as Ctrl-C does in `rag-query`, and frees the slot at once. If it lands while
  the model reads the prompt, Ollama may finish that step first (see Known limitations).
- **Ingest jobs run one at a time** (`409` while one runs, whichever replica is asked), and
  a running `rag-ingest` holds them off as well. A job whose server died before it ended
  reads `failed`, with `"abandoned": true`; the next ingest cleans up what it left. The last
  100 jobs are kept, in `var/jobs.sqlite3`. When a job publishes a new index, the server switches to it;
  answers already streaming finish on the old one. An index that `rag-ingest` publishes
  outside the server is picked up on the next request.
- **A request cannot choose a component.** The query body is the question and, optionally,
  the documents to answer from; an extra key such as `"llm"` is refused with `422`.
- **No host paths in any response**: only corpus-relative ones.

### Access

| Variable | Default | |
| --- | --- | --- |
| `RAG_API_KEYS_FILE` | unset | the API keys, made with `rag-keys`; keep it in `var/` (below) |
| `RAG_API_TOKEN` | unset | one more key, named `token`, with every scope |
| `RAG_API_RATE_LIMIT` | `60` | requests a minute each key may make, or each address when no key is configured |
| `RAG_API_TRUSTED_PROXIES` | unset | the reverse proxy's own IP address(es), whose `X-Forwarded-For` names the client; unset, nobody's is believed |
| `RAG_API_HOST`, `RAG_API_PORT` | `127.0.0.1`, `8000` | `--host` and `--port` override them |
| `RAG_API_MAX_CONCURRENT` | `1` | answers streamed at once |
| `RAG_API_METRICS_PORT` | unset | when set, the [metrics](#metrics) for Prometheus, on the API's host and this port |

**Keys.** Each caller gets a key of its own, with a name and scopes, so one can be revoked
without the others:

```bash
export RAG_API_KEYS_FILE=$PWD/var/api-keys.json
uv run rag-keys add laptop --scope query,ingest   # prints the token, once
uv run rag-keys add bot --scope query
uv run rag-keys list                              # names, scopes and dates; never a token
uv run rag-keys revoke bot                        # a running server refuses it within 5 s
```

- **A key is sent as `Authorization: Bearer <token>`.** The file keeps only each token's
  sha256, so a lost token is revoked and replaced, never recovered. `rag-keys` exits 0 when
  done, 1 when there was nothing to do (a name taken, or one the file does not hold), 2 when it
  cannot run.
- **Scopes:** `query` asks questions and lists the documents; `ingest` starts and reads ingest
  jobs. The docs and the schema take any valid key; the health probes take none. A key
  without the route's scope gets `403`.
- **The file lives in `var/`,** which the [compose stack](#deployment) mounts as a folder: a
  file mounted on its own would keep its old version in the container after `rag-keys`
  replaced it. A running server reads it again within 5 s of a change. One that is missing or does not
  parse is refused whole: every key gets `503`, and `GET /v1/health` is `503` and says why,
  never which key (the server log says that), until it parses again; `RAG_API_TOKEN` still
  works.
- **Back the file up with `var/`.** It holds only hashes, so a copy gives away no token, but
  without it every key must be made again and handed out anew.
- **Logs and traces carry the key's name** (`api_key`, `rag.api_key.name`), never its token.

**What a refused request gets,** before any answer starts:

| Status | When |
| --- | --- |
| `401` | a key is configured, and the request carries no valid one |
| `403` | the key lacks the route's scope; or the request comes from a web page (`Origin`); or, with no key configured, its `Host` is not loopback |
| `413` | its body is over 64 KiB, checked before it is read or parsed |
| `429` | a rate limit, with `Retry-After` (below) |
| `503` | the keys file cannot be used (`Retry-After: 5`); or, for a question, the server is busy, a dependency is down, or there is no index |

- **Without a credential, the server listens only on this machine.** With neither a keys file
  nor a token, `rag-serve` refuses any other `--host`, and the server refuses requests whose
  `Host` header is not loopback, which stops DNS rebinding.
- **Rate limits.** Each key may make `RAG_API_RATE_LIMIT` requests a minute (a minute's worth
  at once, then one per refill), and without any key configured, each client address. Ten
  failed authentications a minute from one address get `429` after that, which slows token
  guessing; a valid key from the same address is never refused for them. The health probes
  are never limited, and each asks Qdrant and Ollama at most once per 5 s, however often they
  are polled.
- **The client's address** is the connection's own unless it comes from an address in
  `RAG_API_TRUSTED_PROXIES`: then it is the one that proxy names in `X-Forwarded-For`. Set it
  to the proxy's own address, never a network range; uvicorn's own `FORWARDED_ALLOW_IPS` is
  ignored.
- **Use plain HTTP only on a network you trust.** A key travels in cleartext without TLS,
  and `rag-serve` warns about it when it listens beyond this machine. The
  [compose stack](#deployment) puts Caddy, with TLS, in front.
- **Browsers are refused.** Any request with an `Origin` header gets `403`, and every POST
  must be `application/json`. So a web page you visit cannot reach the server, even on
  localhost. Scripts, `curl` and the CLI send no `Origin`.

Serving another machine on your network, with a key:

```bash
export RAG_API_KEYS_FILE=$PWD/var/api-keys.json
TOKEN=$(uv run rag-keys add desktop --scope query)
uv run rag-serve --host 0.0.0.0
# from the other machine, with that token:
curl -N -X POST http://<server>:8000/v1/query -H "Authorization: Bearer $TOKEN" \
     -H 'content-type: application/json' -d '{"question": "What is GLIDER?"}'
```

**Several replicas** (NFR-5). Any replica answers any request: the index is served through
Qdrant's alias, read on every request; the ingest jobs are rows in `var/jobs.sqlite3`; the keys
are the file; and what a replica caches can be rebuilt from those. So replicas that share
Qdrant and one `var/` behave as one service, with these limits:

- **Ingestion runs on one host,** since the writer lock and the job records live in its `var/`.
- **The answer slots and the rate limits are each replica's own:** two replicas allow twice
  `RAG_API_MAX_CONCURRENT` answers, and a key twice its rate.
- **One Ollama queues every replica's answers,** so more replicas pay off only once the model
  server scales too.

Ctrl-C stops `rag-serve`: answers in flight get up to 5 seconds, then it exits 0. A
second Ctrl-C in those seconds does not hurry it, though uvicorn offers one: the 5
seconds still run out, then the server's own shutdown (which reports an ingest job it
abandons) is skipped, and uvicorn logs the cancelled tasks as errors. It still exits 0.
A SIGTERM stops it the same way as one Ctrl-C, and the process then ends by that signal
(status 143), as service managers expect. It exits 2, with the reason, when it cannot
start: invalid settings, a non-loopback host without a credential, a configuration error,
Qdrant or Ollama not answering, or the port in use, the metrics' included.

## Deployment

`compose.yaml` runs the API as a stack, with TLS in front:

- Qdrant, the index;
- Ollama, with the model `config.yaml` answers with;
- `rag-serve`, built from the `Dockerfile` with CPU torch and its two models inside, so it
  fetches nothing at run time;
- Caddy, which terminates TLS and balances the app's replicas.

**Before the first start, the costs.**

- **Downloads:** the first build downloads CPU torch, the stack, CPython and both models,
  about 0.55 GB; the Ollama image is about 3.8 GB. The stack keeps its own models, so mistral
  comes down again, about 4.1 GB beside the host's copy.
- **Memory:** with mistral loaded and two replicas, the stack holds about 7.5 GB. Stop the
  host's own model first (`ollama stop mistral`), and the stack's before a host `rag-query`,
  which talks to the host's Ollama.

```bash
cp .env.example .env     # then fill in RAG_UID and RAG_GID (id -u, id -g) and
                         # RAG_QDRANT_API_KEY (openssl rand -hex 32)
mkdir -p var             # the state the app shares with the host's CLI: Docker must not make it
docker compose up -d     # builds the image, pulls mistral once, starts the stack
docker compose ps        # every service healthy, after a few minutes the first time
```

Then, from the host, a key, Caddy's certificate and the first ingest:

```bash
set -a; . ./.env; set +a              # a host shell reads the environment only
export RAG_API_KEYS_FILE=$PWD/var/api-keys.json
TOKEN=$(uv run rag-keys add laptop --scope query,ingest)
docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt var/caddy-root.crt
curl --cacert var/caddy-root.crt https://localhost/v1/health/live    # 200, over TLS
curl --cacert var/caddy-root.crt -X POST https://localhost/v1/ingest -H "Authorization: Bearer $TOKEN" \
     -H 'content-type: application/json' -d '{"rebuild": false}'
```

Questions then go to `https://localhost/v1/query` as in [HTTP API](#http-api), with the key.
Until `rag-keys` has made the keys file, every key gets `503` and readiness says why, while
liveness stays `200`. The host's `rag-ingest` and `rag-keys` work on the same `var/`, under
the same uid.

**What the stack sets.**

- **`config.yaml` is this checkout's,** mounted read-only over the copy in the image, so the
  host's `rag-ingest` and the stack's ingest jobs work from one file. The overlay
  `config.docker.yaml` ([Overlays](#overlays)) adds where Ollama and Qdrant are on the stack's
  network. Both, and the Caddyfile, are read at start: after an edit,
  `docker compose up -d --force-recreate app` (or `caddy`). Some edits need more
  ([Changing a model](#changing-a-model-in-the-stack)).
- **The app runs as `RAG_UID:RAG_GID`,** with a read-only filesystem: it writes only to
  `var/`, which is mounted as a folder with the keys file in it, and to `/tmp`.
- **Caddy's address is the one trusted proxy** (`RAG_API_TRUSTED_PROXIES`). The app's port is
  never published, since a published port's connections would come from inside the network;
  nor are the metrics' (9464), which carry no key.
- **Qdrant needs `RAG_QDRANT_API_KEY`,** and compose refuses an empty one: Qdrant would read it
  as no key at all. Its port is on `127.0.0.1` only, for the host's CLI. A `curl` of its API
  passes `-H "api-key: $RAG_QDRANT_API_KEY"`; `/readyz` needs none. Its web UI is off
  (`/dashboard` answers 404): it is served without the key, and nothing here uses it.
- **A name of your own:** set `RAG_SITE_ADDRESS` in `.env`. A local name (`localhost`,
  `*.localhost`, `*.local`, `*.internal`, `*.home.arpa`, an IP address) gets a certificate
  from Caddy's own CA, whose root is the file copied above. A public name gets one from
  Let's Encrypt.
- **Caddy's ports are on `127.0.0.1` only,** until `RAG_BIND_ADDRESS` in `.env` says otherwise.
  **A public site needs both:** `RAG_SITE_ADDRESS`, its name, and `RAG_BIND_ADDRESS=0.0.0.0`,
  every interface. With the name alone, Let's Encrypt cannot reach Caddy on ports 80 and 443,
  and there is no certificate.
- **Readiness stays inside.** Caddy answers `404` for `/v1/health`, which needs no key and says
  when the last ingest ran, how many documents there are and which dependency is down. It
  passes `/v1/health/live`. On the host, this prints the status and the body, a `503`'s too:

  ```bash
  docker compose exec app python -c "import http.client; c = http.client.HTTPConnection('127.0.0.1', 8000); c.request('GET', '/v1/health'); r = c.getresponse(); print(r.status, r.read().decode())"
  ```

  An alert that names `/v1/health` means this command. With two replicas, `--index 2` after
  `exec` asks the second.
- **Each container's log is capped** at 50 MB (`docker compose logs` reads what is left), and
  Qdrant's usage statistics, which it sends its vendor by default, are off.
- **A hung Qdrant** costs a question at most `deadline_s` + 1 s, 16 s, at each step that needs
  it. First comes the check of which index is live: a failure there is a `503`. Then the
  retrieval, once the answer's stream has begun: a failure there is an `error` event. A Qdrant
  that slows down before it hangs can cost both, and picking up a new index has a budget of its
  own. Each covers a request from its connection to its last byte, but not the lookup of
  Qdrant's host name.
- **The stack's subnet is `172.31.9.0/24`,** so that Caddy can have a fixed address. If this host's
  own network uses it (AWS's default VPC is `172.31.0.0/16`), change it in `compose.yaml`: the
  subnet and its `ip_range`, Caddy's `ipv4_address`, and `RAG_API_TRUSTED_PROXIES`, which must be
  that same address.

**Two replicas:** set `RAG_APP_REPLICAS=2` in `.env`, then `docker compose up -d`. Every later
`up` keeps the count, an upgrade's included. Caddy finds the replicas through Docker's DNS
every 5 s, and sends a new request to the one with the fewest open. A replica
that refuses the connection, stopping or restarting, is passed over, and the request tried on
another. Caddy 2.11 runs no health check of its own over replicas it discovers this way: a
replica's liveness is the image's `HEALTHCHECK`, which `docker compose ps` shows. The limits
are those of [several replicas](#access): ingestion runs on one host, the slots and rate
limits are each replica's own, and one Ollama queues every replica's answers.

**Changing a secret or a setting in `.env`:** edit it, load it again, then recreate what uses it:

```bash
set -a; . ./.env; set +a     # a variable already in the shell wins over the file
docker compose up -d
```

Without the first line, a shell that loaded the old `.env` hands compose the old values, and a
token you replaced keeps working. To drop a variable, leave it empty rather than delete its line.
Keys made with `rag-keys` need none of this: a revocation reaches the app within 5 s.

**Upgrading the stack:** `git pull`, `docker compose build app`, `docker compose up -d`. When a
release changes how documents are split or embedded, its notes say so, and an ingest follows.

**The observability profile** adds Jaeger (`http://127.0.0.1:16686`), Prometheus
(`http://127.0.0.1:9090`), which scrapes every replica, and Alertmanager
(`http://127.0.0.1:9093`), all on loopback:

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318 docker compose --profile observability up -d
```

The endpoint is set for that one command, not in `.env`: a host shell loads `.env` too, and
would send its own traces to an address only the stack resolves (Tracing keys on that
variable alone; `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` on its own turns nothing on). A later
`docker compose up -d` without it recreates the app untraced.

**The hosted fallback** needs the image built with its extra, and its key: set
`RAG_IMAGE_EXTRAS=fallback` and `RAG_FALLBACK_API_KEY` in `.env`, and add
`pipeline: {query: {fallback_llm: components.llms.groq_fallback}}` to `config.docker.yaml`.
Then `docker compose build app` and `up -d`.

**Stopping.** `docker compose stop` gives answers in flight 5 s, as Ctrl-C does, and the app
then exits with status 143: the SIGTERM ended it, as service managers expect, and the init
compose gives it passes that status on. A second SIGTERM does not hurry it. 137 would mean
Docker killed it after `stop_grace_period`, 30 s, which covers the 5 s and a trace collector
that does not answer.

### Changing a model in the stack

Recreating the app picks up an edit of `config.yaml`, but the models are elsewhere:

- **Another embedder or reranker:** `docker compose build app`, then `docker compose up -d`. The
  image carries the models `config.yaml` named when it was built, and runs offline. Without the
  build the app restarts in a loop, exiting 2, and its log says it "couldn't connect to
  'https://huggingface.co'": the model is not in the image. A new embedder also needs a
  `rag-ingest`, as it does anywhere.
- **Another llm:** pull it into the stack's Ollama first,
  `docker compose exec ollama ollama pull phi3`, then recreate the app. `ollama-pull` fetches
  `mistral` alone, and without its model the app restarts in a loop, exiting 2.
- **Another CPU:** every Ollama llm in `config.yaml` sets `num_thread: 10`, the physical cores
  of the machine it was measured on. Set your own number, in `config.docker.yaml` if only the
  stack runs there.
- **The model unloads after five idle minutes,** Ollama's default, and the next question waits
  for a reload and a full prefill. `OLLAMA_KEEP_ALIVE` on the `ollama` service changes that, at
  the cost of about 5 GB held for as long.
- **A GPU:** give the `ollama` service one in a `compose.override.yaml`, which compose reads by
  itself. The host needs the NVIDIA Container Toolkit. This has not been tried here, where
  there is no GPU:

  ```yaml
  services:
    ollama:
      deploy: {resources: {reservations: {devices: [{driver: nvidia, count: all, capabilities: [gpu]}]}}}
  ```

## Backup and restore

What a host holds that a fresh clone does not, and what brings each back:

| What | Why it matters | Back it up | Restore it |
| --- | --- | --- | --- |
| `corpus/` and `config*.yaml` | the source of truth: the index is built from them, `config.local.yaml` included, which git ignores | git, or a copy of the files | put them back, then `rag-ingest` |
| `var/api-keys.json` | the API keys, as hashes only; without it every key must be made again | a copy | put it back; a running server sees it within 5 s |
| `.env` | Qdrant's key, the API token, the fallback's key. These are secrets: keep the copy as you keep passwords | an encrypted copy | put it back, then `docker compose up -d` |
| the `caddy-data` volume | Caddy's own CA, which your clients may trust, or its Let's Encrypt account and certificates | `mkdir -p caddy-data && docker compose cp caddy:/data/. ./caddy-data`: private keys, so keep it as `.env` (git ignores `caddy-data/`) | `docker compose cp ./caddy-data/. caddy:/data`, then `docker compose restart caddy` |
| the index | it answers the questions; it can be rebuilt | `rag-backup create` | `rag-backup restore`, or `rag-ingest` |

`rag-backup` covers the last row. The job records in `var/jobs.sqlite3` are a history, and not
worth a backup.

```bash
set -a; . ./.env; set +a          # RAG_QDRANT_API_KEY, which the stack's Qdrant requires
uv run rag-backup create          # snapshot the live index, then keep the newest 7 (--keep N)
uv run rag-backup list            # what is on disk, newest first
uv run rag-backup restore backups/rag_qa/<name>.snapshot --dry-run   # check it, change nothing
uv run rag-backup restore backups/rag_qa/<name>.snapshot             # make it the live index
uv run rag-ingest                 # then catch up with what changed in corpus/ since
```

A backup is two files in `backups/rag_qa/` (`RAG_BACKUP_PATH` moves `backups/`): the snapshot,
and a `.json` file with its sha256, the list of documents and Qdrant's version. Copy the two
together. They hold your documents' text, so only your user can read them, and git ignores them.
`--keep` counts and deletes only whole backups under the names `create` gave them, so a copy
you rename stays. The folder is named after the collection, not the server: give a second
Qdrant with the same collection name its own `RAG_BACKUP_PATH`.

- **Creating one pauses nothing:** questions are answered throughout. It holds the lock
  `rag-ingest` holds, so an ingestion that starts in that second or two exits 2, and so does a
  backup started during an ingestion.
- **`rag-backup` exits** 0 when done, 1 when it failed after starting, and 2 when it could not
  start, having changed nothing.

### Restoring

A restore uploads the backup as a new version of the index, then switches to it at once, so a
running `rag-serve` moves to it at its next question. If anything fails before the switch, the
live index stays as it was.

- **It refuses, changing nothing,** a damaged file, a backup made with another embedder than the
  config's, a Qdrant that cannot take it (Qdrant restores on the same minor version, at the same
  patch or later, or on the next minor), and an alias that `rag-ingest` did not make. `--dry-run`
  asks the same questions.
- **To switch back,** run the command it prints. It points the alias at the version that was live
  before. The next `rag-ingest` then deletes the restored one, which is newer. It needs
  `RAG_QDRANT_API_KEY` in your shell; after a restore run with `docker compose run`, it names
  `127.0.0.1:6333`, for the host.
- **If the switch fails and Qdrant cannot be asked whether it happened,** the command says so and
  prints a `curl` that shows what `rag_qa` names. Run it before restoring again.
- **Restoring over a bad ingest:** a restore keeps whatever was live as the previous version. If
  that was a bad ingest, the older good version is deleted, and the printed command points back
  at the bad one. The backup is then your only good copy, so keep it. A live version that
  is half-written, or no longer holds as many chunks as it lists (something uploaded over it),
  is deleted instead, and the good one before it is kept.
- **A lost live collection** takes its alias with it, and the version before it survives. To serve
  that one, [point the alias at it](#pointing-the-alias-at-a-generation), with no backup needed.
  To get the lost one back, restore it.
- **Use `rag-backup restore`, never Qdrant's own upload endpoint:** an upload to a name that
  exists, the alias `rag_qa` included, overwrites that collection's data in place. And never
  delete `snapshots/tmp/` inside the Qdrant container: every upload would then fail.

### Scheduling

With cron, every night at 3, and once more after five minutes if an ingestion was running:

```cron
0 3 * * * cd /path/to/RAG_System && set -a && . ./.env && set +a && { ~/.local/bin/uv run --no-sync rag-backup create || { sleep 300; ~/.local/bin/uv run --no-sync rag-backup create; }; } >> var/backup.log 2>&1
```

Or with systemd, as two files in `~/.config/systemd/user/`:

```ini
# rag-backup.service
[Unit]
Description=Back up the RAG index
StartLimitIntervalSec=1h
StartLimitBurst=6

[Service]
Type=oneshot
WorkingDirectory=/path/to/RAG_System
EnvironmentFile=/path/to/RAG_System/.env
ExecStart=%h/.local/bin/uv run --no-sync rag-backup create
Restart=on-failure
RestartSec=5min
```

```ini
# rag-backup.timer
[Unit]
Description=Back up the RAG index every night

[Timer]
OnCalendar=*-*-* 03:00
Persistent=true

[Install]
WantedBy=timers.target
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now rag-backup.timer
loginctl enable-linger            # so that it runs while you are logged out
```

On a host with the [stack](#deployment) and no uv, run it in the app's image. Make `backups/`
first, or Docker makes it as root and the backup cannot write there:

```bash
mkdir -p backups
docker compose run --rm -T --no-deps --entrypoint rag-backup \
  -v "$PWD/backups:/app/backups" app create
```

`restore` runs the same way, on `/app/backups/rag_qa/<name>.snapshot`.

- **No alert fires when backups stop.** `rag-backup list` shows the newest: look at it after any
  change to the schedule.
- **Copy them off the host:** a disk that dies takes both the index and its backups. For example
  `rclone copy backups/ remote:rag-backups`, or `aws s3 sync backups/ s3://bucket/rag-backups`,
  after each run.

### What is lost, and how long a restore takes

- **What is lost (RPO):** for the index, whatever was ingested since the last backup, a day at
  most with the schedule above, and `rag-ingest` adds it again from `corpus/`. For the corpus
  itself, whatever your own copy of it lacks.
- **How long it takes (RTO):** a few seconds from a backup on disk. For this repository's corpus,
  1,708 chunks in a 10 MB backup, it took under 2 s on the reference laptop. Rebuilding with
  `rag-ingest` instead took two and a half minutes there, and grows with the corpus
  ([Ingestion](#ingestion)).

## Configuration

All wiring lives in `config.yaml`, which has two halves. `components` is a library of
things that can be built, and `pipeline` picks which ones to use. Switching a model or an
embedder means changing one pipeline reference; no code changes.

Common changes:

- **Low on memory:** set `pipeline.query.llm` to `components.llms.phi3_ollama`.
- **Non-English documents:** set `pipeline.ingestion.embedder` to
  `components.embedders.multilingual_mpnet_cpu`, then run `rag-ingest` again.
- **Another file type:** `pipeline.ingestion.loaders` maps each file extension to a
  loader, for example `".md": components.loaders.txt`. Files with an unlisted
  extension are skipped and reported.
- **Chunking per file type:** `pipeline.ingestion.splitter` chunks every file, unless
  `pipeline.ingestion.splitters` names another splitter for its extension. Each key there
  must also be in `loaders`:

  ```yaml
  pipeline:
    ingestion:
      splitter: components.splitters.english_recursive
      splitters:
        ".md": components.splitters.markdown   # cuts at headings first
  ```

  The map is empty by default. Edit it, or either splitter's entry, and the next
  `rag-ingest` re-embeds only the files whose chunking changed: each document records the
  splitter that chunked it.
- **A maximum file size:** `pipeline.ingestion.max_file_mb`, in MB of 1,000,000 bytes, is
  50 in `config.yaml`, above the largest corpus file (25.4 MB). A larger file is skipped
  and reported with its size, as an unlisted extension is, and never read. A file indexed
  earlier that a lowered limit now skips is removed from the index, as a deleted file is.
  Leave the key out for no limit.

The whole config is checked when it loads. A typo in a key, a reference to a component
that does not exist, or a `_target_` outside the allowed packages stops the command
with an error naming the problem, before any model loads.

Changing the embedder invalidates the existing index. `rag-query` then refuses it,
before loading any model, until `rag-ingest` has rebuilt it, which a changed embedder
makes a full rebuild. Switching only between a `_cpu` entry and its `_cuda` twin keeps
the index.

Paths inside `config.yaml` are relative to the file itself, so the project runs from any
directory. Environment variables override them, and the store's settings:

| Variable | Overrides |
| --- | --- |
| `RAG_CONFIG` | which config file to load |
| `RAG_CONFIG_OVERLAY` | a YAML file merged over the config before it is checked ([below](#overlays)) |
| `RAG_DATA_PATH` | the documents folder, default `corpus/` |
| `RAG_STATE_PATH` | `paths.state`, default `var/`: the writer lock, never the index; every writer of one collection must share it |
| `RAG_BACKUP_PATH` | `paths.backups`, default `backups/`: where `rag-backup` keeps its [backups](#backup-and-restore) |
| `RAG_QDRANT_URL` | the Qdrant server, default `http://localhost:6333` |
| `RAG_QDRANT_COLLECTION` | the index's name, default `rag_qa`; another name is a separate index (a scratch one, say) |
| `RAG_QDRANT_API_KEY` | Qdrant's API key, when it has one; read from the environment only, never from a file |
| `RAG_FALLBACK_API_KEY` | the [hosted fallback](#hosted-fallback)'s API key, whatever its provider; read from the environment only |

`RAG_VECTOR_STORE_PATH`, v0.3's index folder, is refused while it is set
([Upgrading from v0.3](#upgrading-from-v03)).

### Overlays

An overlay adapts the config to where it runs without editing it. `RAG_CONFIG_OVERLAY` names
a YAML file holding only the keys to change, and it is merged over the config before anything
is checked:

- mappings merge key by key, at any depth;
- a list, a value or `null` replaces what it is set over;
- every rule applies to the result, and a path in either file is relative to the config
  file's folder.

```yaml
# point the model at a GPU host, leaving the rest of config.yaml as it is
components:
  llms:
    mistral_ollama:
      base_url: "http://gpu-box:11434"
```

Nothing is merged unless the variable names a file: an overlay that loaded by being there
could change what tier 2 hashes without anyone noticing. `config.docker.yaml` is the
[compose stack's](#deployment): it sets only where Ollama and Qdrant are on the stack's
network, which tier 2 does not hash, so `rag-eval check` gives the same answer with it.

No credential belongs in a config file. Anywhere in `components`, a key named like one is
refused at load, without its value in the message:

- `api_key`, `apikey`, `token`, `password`, `secret`, `authorization` or
  `proxy_authorization`;
- or a name ending in `_api_key`, `_apikey`, `_token`, `_password` or `_secret`;
- in any case, with `-` read as `_`, so a `default_headers` entry such as `X-API-Key` or
  `Authorization` counts.

The rule reads names, never values, so it is a backstop and not a scanner: a secret under
another name still loads. `.env.example` lists the variables a shell sets: copy it to `.env`
(gitignored), fill it in, and load it with `set -a; . ./.env; set +a`. rag_qa never reads
either file.

### Hosted fallback

When Ollama cannot answer, an OpenAI-compatible provider can answer in its place. It is off
by default, and while it is off nothing leaves this machine.

- **When it answers.** A question goes to Ollama, as always. It goes to the fallback only
  when Ollama cannot take it: its circuit breaker is open, or the connection to it failed
  twice before the first token. An Ollama that answered with an error, or timed out, is
  reported as before, and once a token has arrived nothing is routed or repeated. With a
  fallback set, `rag-query` and `rag-serve` start while Ollama is down, with a warning.
- **What leaves the host.** When the fallback answers, the question and its retrieved
  chunks are sent to the provider at the entry's `base_url`. `rag-query` prints
  "(answered by the hosted fallback, …)" under such an answer, the API's `done` event names
  it in `model`, and `rag-serve` logs a warning for each one.
- **Turning it on:**

  ```bash
  uv sync --extra fallback          # a plain `uv sync` removes it again
  export RAG_FALLBACK_API_KEY=...   # or set it in .env and load that
  ```

  then set `pipeline.query.fallback_llm: components.llms.groq_fallback` in `config.yaml`.
  That entry is Groq's `openai/gpt-oss-120b`, a reasoning model: `reasoning_effort: low`
  and `include_reasoning: false` keep its reasoning short and out of the reply. An entry of
  your own must be on `langchain_openai.ChatOpenAI`, with a `base_url`, `max_retries: 0` and
  a `timeout`, which the config's load checks: the OpenAI SDK would otherwise retry twice on
  its own, hiding a dead provider for minutes. Its `base_url` must be `https`, or `http` to
  this machine (`localhost`, `127.0.0.1`, `::1`), and hold no user or password: the provider
  gets the key and every question's chunks.
- **What it never does.** Tier 2 never uses it: `rag-eval generate` measures the model
  `pipeline.query.llm` names. And with a fallback set, Ollama is not asked at start-up
  whether it has the model, so a model that was never pulled shows at the first answer.

## Adding documents

Add, edit or delete files in `corpus/`, then run `uv run rag-ingest` again. Only new and
changed files are loaded and embedded, and the chunks of deleted ones are removed, so a
run where little changed takes seconds. Embedding the whole sample corpus (three PDFs,
561 pages) takes about two minutes on CPU. The progress goes to stderr and the summary to
stdout; the summary ends with the run's throughput, pages loaded, chunks embedded and
points written per second ([Capacity planning](#capacity-planning)).

- A file that fails to load keeps the chunks it had, and the run exits 1 naming it. The
  next run tries it again.
- `rag-ingest --rebuild` re-embeds everything into a fresh index. A changed embedder does
  that by itself; a changed splitter re-embeds the files it chunks.
- Each run that changes something builds a new version of the index, a *generation*, as a
  Qdrant collection of its own: `rag_qa--gen-<time>-<id>`. Then it points the alias
  `rag_qa` at it, in one atomic step. So a crash or an error never leaves a half-written
  index, and a question is answered from the old version or the new one, never a mix.
  The previous generation is kept for questions still using it; older ones are deleted.
- One `rag-ingest` or `rag-backup` runs at a time per checkout. A second one exits 2 at once,
  saying another is running; the lock is `var/ingest.lock`. Another checkout on the same machine
  has a `var/` of its own, but the same Qdrant and the same `rag_qa` alias by default:
  give it a collection of its own, such as `RAG_QDRANT_COLLECTION=e2e`, or a run in each
  can delete the other's new generation.

### Pointing the alias at a generation

Deleting the collection the alias points at, by hand or by accident, deletes the alias
with it. `rag-query` then finds no index, and names the newest generation that is still
complete. To serve it again without re-ingesting, point the alias at it (here at
`rag_qa--gen-20261017T120000123456Z-1a2b3c4d`):

```bash
set -a; . ./.env; set +a     # RAG_QDRANT_API_KEY, which the stack's Qdrant requires
curl -s -X POST 127.0.0.1:6333/collections/aliases -H 'content-type: application/json' \
     -H "api-key: $RAG_QDRANT_API_KEY" -d '{"actions": [{"create_alias": {"collection_name": "rag_qa--gen-20261017T120000123456Z-1a2b3c4d", "alias_name": "rag_qa"}}]}'
```

Or run `rag-ingest`, which publishes a new generation, and keeps the complete ones it finds
when there is no alias. With the same `-H "api-key: $RAG_QDRANT_API_KEY"`,
`curl -s 127.0.0.1:6333/aliases` shows where the alias points, and
`curl -s 127.0.0.1:6333/collections` lists the generations.

## Evaluation

`rag-eval` measures the pipeline against a golden set, `eval/eval_dataset.jsonl`: 25
questions about the sample corpus, each checked by hand against its PDF. 20 can be
answered from the corpus, and each names the pages that hold its answer. For the other 5,
the right answer is a refusal. The quality bar has two tiers, and CI enforces both
against the floors in `eval/thresholds.yaml`.

**Tier 1, retrieval**, recomputed by CI on every pull request and every push to `main`:

```bash
uv run rag-eval retrieval        # hit rate, MRR and recall over the 20 answerable questions
```

It needs the index and the embedder but not Ollama, and takes under a minute here. The
v0.3 baseline is hit rate 0.950, MRR 0.796 and recall 0.858, with the reranker on (0.800,
0.588 and 0.717 without it). Exit 1 means a floor was missed, and 2 that it could not run.

**Tier 2, the answers**, scored offline, committed, then checked by CI:

| Command | Does | Cost |
| --- | --- | --- |
| `rag-eval generate` | answers all 25 questions the way users get answers, and records the answers, the chunks each prompt got with their digest, and the timings in `eval/runs/answers-latest.json` | about 70 min on this laptop CPU; needs the index and `mistral` |
| `rag-eval score` | scores those answers with RAGAs (faithfulness, answer relevancy, context precision, context recall) using a local judge, plus the decline rate on the 5 unanswerable questions; writes `eval/runs/generation-latest.json` | 13–18 h on a CPU, about 35 min on a Colab T4: score on a GPU notebook (below) |
| `rag-eval check` | compares the committed run with this checkout and the floors | instant; no models, no Ollama. The last step of CI's `check` job |

The judge is `rag-judge`, built from `eval/judge.Modelfile` on `gemma2:9b`
(`ollama create rag-judge -f eval/judge.Modelfile`). `score` needs the `eval` extra,
`uv sync --extra eval`, which CI never installs. Do not run the generator and the judge
together on a 16 GB machine: `ollama stop mistral` before scoring locally.

**A committed run goes stale when its inputs change.** It records a fingerprint of what
produced it, and `check` fails on any part that moved, naming the re-run that fixes it:

- **generate and score:** the prompt, an llm, retriever or reranker setting,
  `reranker_candidates`, a corpus file, the embedder, a splitter in use, the loaders or a
  golden question. `max_file_mb` counts only through the files it skips;
- **score only:** a reference answer, the decline marker or the judge's Modelfile;
- **nothing:** comments, a question's `notes` or `expected_sources`, and runtime-only llm
  keys such as `keep_alive`.

`check` also recomputes the averages and the failure counts from the file's own items, and
refuses a file that was edited by hand.

Code is not fingerprinted: after a change that alters answers, re-run tier 2 by hand.
`rag-eval check --with-index`, run locally, covers the retrieval half of that. It retrieves for all
25 questions and fails if a context is no longer the one its answer was made from. It needs Qdrant,
the index and a run that recorded the digests, which the v0.3 baseline did not.
The v0.3 baseline is faithfulness 0.908, answer relevancy 0.719, context precision
0.920, context recall 1.000 and decline rate 0.6, and each floor is 0.05 below. A hand
check found the judge lenient: it scored two wrong answers as faithful. So read tier 2
as a regression alarm rather than a measure of absolute quality.

**Scoring on Colab or Kaggle.** The v0.3 baseline was scored this way, on a T4:

1. On a GPU runtime, install Ollama at the pinned version, so that the judge's digest
   matches this machine's: `apt-get install zstd`, then
   `curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.22.1 sh`. Start
   `ollama serve` in the background (a notebook has no systemd).
2. `ollama pull gemma2:9b`. Clone the repository at the commit holding your
   `answers-latest.json`, install uv, and run `uv sync --extra eval`.
3. `ollama create rag-judge -f eval/judge.Modelfile`.
4. `uv run --no-sync rag-eval score --out <a mounted Drive folder>/generation-latest.json`.
   A run that disconnects resumes from its checkpoint beside the output,
   `generation-latest.partial.jsonl`, when you run the same command again.
5. Commit the scores as `eval/runs/generation-latest.json`. On your machine,
   `uv run rag-eval check --with-ollama` also compares the recorded model digests with your
   local ones.

## Observability

Every command logs through one formatter; `rag-serve` can serve its metrics to Prometheus,
which alert rules watch; and `rag-serve`, `rag-query` and `rag-ingest` can send traces to an
OpenTelemetry collector. None of them ever holds a question's or an answer's text.

### Logs

Every command writes its log to stderr, and its results to stdout: `rag-ingest`'s summary,
`rag-query`'s answers, `rag-eval`'s tables. uvicorn's lines go through the same formatter
as ours.

- **JSON lines** when stderr is not a terminal (a pipe, a file, a container's log), or with
  `RAG_LOG_FORMAT=json`. **Console lines** otherwise, or with `RAG_LOG_FORMAT=console`,
  which keeps a run piped into `tee` readable. `rag-ingest`'s console lines are its progress
  as it always read; `rag-serve`'s carry the time, the level and the logger.
- **Each JSON line** holds `event` (the message), `level`, `logger`, `timestamp` (UTC) and
  its own fields, plus the request's `request_id` in the API, and the job's `job_id` in an
  ingest job. While [tracing](#traces) is on, a line logged under a span carries its
  `trace_id` and `span_id` too. A complete answer logs one line, in the API and in
  `rag-query`:

  ```json
  {"event": "Answered by components.llms.mistral_ollama in 176.3 s (first token at 157.0 s), 1,302 input and 87 output tokens.", "ttft_ms": 157033.6, "total_ms": 176273.5, "model": "components.llms.mistral_ollama", "input_tokens": 1302, "output_tokens": 87, "level": "info", "logger": "rag_qa.api.routes", "request_id": "…", "timestamp": "…"}
  ```

- **Levels:** our own lines from INFO, other libraries' from WARNING, and pypdf's from ERROR
  (a broken PDF is reported once, by the run). `rag-eval` logs warnings only.
- **No question, prompt or answer text, ever:** a traceback is plain text in every format,
  without the variables of its frames.
- **Not every stderr line is JSON.** The model loader's own `Loading weights` progress bar
  still prints between JSON lines when a model loads; `HF_HUB_DISABLE_PROGRESS_BARS=1`
  silences it. So does the Hugging Face Hub's own warning for each cached model when
  `HF_HUB_OFFLINE=1`; `HF_HUB_VERBOSITY=error` silences that. The image sets both. The embedding
  progress bar is off in JSON mode.

### Metrics

```bash
RAG_API_METRICS_PORT=9464 uv run rag-serve
curl -s 127.0.0.1:9464/metrics | grep -E '^(rag_|gen_ai_)'
```

The metrics listen on a port of their own, on the API's host (`127.0.0.1` unless `--host`
says otherwise), with no token: they hold counts and times, never a question, a path or a
key. Off unless the variable is set; a port in use stops `rag-serve` with exit 2.

| Metric | Measures |
| --- | --- |
| `rag_retrieval_seconds` | one retrieval's query embedding and vector search, the rerank left out: what NFR-1 bounds (p95 under 0.3 s) |
| `rag_rerank_seconds` | one retrieval's rerank |
| `rag_sources_seconds` | from a question to its `sources` event: what NFR-2a bounds (p95 under 2 s, with the model idle) |
| `rag_ttft_seconds` | from a question to its first token (NFR-2b), answers cancelled after it included |
| `rag_abandoned_seconds{waiting_for}` | how long a question had waited when its client left before the first token, by what it still waited for: `sources`, or `first_token` after them. The latency alerts count those past their objective as slow |
| `rag_answer_seconds` | from a question to the end of its complete answer |
| `gen_ai_client_token_usage` | the input and output tokens of each answer, by provider and model, as the OpenTelemetry GenAI conventions name them |
| `rag_answers_total{outcome}` | answers whose stream began: `answered`, `failed` (an `error` event after the 200), or `cancelled` (the client left) |
| `rag_fallback_answers_total` | answers the hosted fallback gave: their question and chunks left this machine |
| `rag_refusals_total{code, reason}` | questions refused before their first byte: `503` `busy`, `dependency_down`, `no_index` or `keys_unreadable`; `500` `error`, an unexpected one; `401` `unauthenticated`, `403` `scope`, `413` `too_large`, `429` `rate_limited` or `auth_limited` |
| `rag_ingest_runs_total{status}`, `rag_ingest_chunks_total` | the API's ingest jobs, by how they ended (an abandoned one as `failed`, counted once, by the replica that finds it: the next to start, or the first asked about it), and the chunks they embedded |
| `rag_breaker_state{breaker, state}` | 1 for each breaker's current state (`qdrant`, `llm`, `fallback`), as `/v1/health` reports them |
| `rag_index_documents` | the documents in the index served, 0 while none is |

Plus the process's own: memory, CPU, open files. A `rag-ingest` run has no listener; its
throughput is in its summary ([Capacity planning](#capacity-planning)).

### Traces

Off unless a collector is named. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to its base address, and
`rag-serve`, `rag-query` and `rag-ingest` send their spans there over OTLP/HTTP (the exporter
adds `/v1/traces`). A throwaway [Jaeger](https://www.jaegertracing.io/), the image the
compose stack pins, takes them and shows them on <http://127.0.0.1:16686>:

```bash
docker run --rm -d --name jaeger -p 127.0.0.1:16686:16686 -p 127.0.0.1:4318:4318 \
  jaegertracing/jaeger:2.23.0@sha256:3823829974ccfc2485d2e48b165579091f32295022ae80ca49704e2f4834116e
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 uv run rag-serve
```

- **An answer over HTTP** is one trace: the request's server span (`POST /v1/query`), and
  beneath it `rag.retrieve` (with `rag.embed_query`, `rag.vector_search` and `rag.rerank`)
  and one `chat {model}` span per attempt at a model. A chat span carries the OpenTelemetry
  GenAI conventions' attributes: the provider, the model asked, its temperature and maximum
  tokens, the server, the token counts and the time to the first chunk; plus the model's
  config reference, the attempt, and whether the hosted fallback answered and why
  (`breaker_open` or `connection_failed`). The health probes are not traced.
- **A `rag-query` question** is a trace of its own, `rag.query`, with the same spans beneath.
- **An ingest** is `rag.ingest`, with a span for the corpus walk, the loading and splitting,
  the embedding and the publishing, and its counts as attributes. An API job's is in the trace
  of the `POST /v1/ingest` that started it.
- **A cancelled answer** (its client left, or Ctrl-C) is marked `rag.cancelled`, with its
  status unset: the client's choice is no error. A failure is status ERROR with `error.type`,
  the exception's class name, never its message.
- **No span holds a question, a prompt, a chunk or an answer,** nor an exception's message or
  stacktrace. The collector is not this host, so spans are scrubbed on the way out: an
  unhandled exception's server span carries an `exception` event with the class name only, and
  the full traceback is in `rag-serve`'s log, on this host. No LangChain callback handler
  is used either: one that waits in the token callback would let a cancel miss the model's
  stream.
- **The settings are the SDK's own:** `OTEL_SERVICE_NAME` (default: the command's name),
  `OTEL_EXPORTER_OTLP_HEADERS`, and `OTEL_EXPORTER_OTLP_TIMEOUT`, which Python's SDK reads in
  seconds, not the specification's milliseconds (default 10). An endpoint that is not an
  http(s) URL stops the command with exit 2.
- **A collector that is down** costs at most that timeout when the command exits, with the
  exporter's warnings in the log; answers are never held up by it.
- **`rag-eval` is never traced,** whatever the shell holds: its record is its files.
- **The server span's HTTP attributes** are the FastAPI instrumentation's defaults, the older
  names (`http.method`, `http.url`); `OTEL_SEMCONV_STABILITY_OPT_IN=http` switches it to the
  stable ones. `http.url` includes the query string; the API reads none, so a client should
  not put a secret in one. FastAPI's own OpenTelemetry support is turned off, so a request has
  one server span, never two.

### Alerts

`deploy/prometheus/rules.yml` holds the alert rules, for S3-9's compose stack, which runs
Prometheus and Alertmanager in its `observability` profile. Four objectives are watched by
burn rate over two pairs of windows, as in Google's SRE workbook: a page when an hour's burn
(and the last 5 minutes') would spend 2% of a 30-day budget, or six hours' 5%; a ticket for a
day's 10%, or three days' 10%.

| Alert | Fires when |
| --- | --- |
| `RagAvailabilityFastBurn`, `…SlowBurn` | more than 1% of questions fail, over 30 days: refused with a 5xx (a 503, or an unexpected 500), or ending in an `error` event; cancelled ones, and the 401, 403, 413 and 429 refusals, which are the client's or the limits' policy, count on neither side |
| `RagRetrievalLatencyFastBurn`, `…SlowBurn` | more than 5% of retrievals take over 0.3 s (NFR-1) |
| `RagSourcesLatencyFastBurn`, `…SlowBurn` | more than 5% of `sources` events take over 2 s (NFR-2a), a client that left after 2 s without them counted as slow; expect the ticket on a CPU host until S3-11's measures land |
| `RagFirstTokenLatencyFastBurn`, `…SlowBurn` | more than 5% of first tokens take over 300 s (NFR-2b): this CPU's class, so a GPU host edits the bucket. A client that left after 300 s without one counts as slow, so a hung model whose users give up still pages; one that left sooner counts on neither side |
| `RagBreakerOpen` | a dependency's breaker has not closed for 5 minutes and keeps opening again, its probes failing; one left half-open by an idle server after its dependency came back does not fire. For the model's, while the hosted fallback answers, a ticket that says answers leave the host |
| `RagIngestFailed` | an API ingest job failed in the last hour, or a replica that started in the last hour found one that a crash had abandoned |
| `RagTargetDown` | a replica has not answered its scrape for 5 minutes |
| `RagTargetMissing` | Prometheus has found no replica to scrape for 5 minutes: every app container has exited |

`deploy/prometheus/prometheus.yml` scrapes every replica of compose's `app` service, found by
DNS on port 9464 (`RAG_API_METRICS_PORT`); for a Prometheus run by hand, its comment gives the
static line for `127.0.0.1:9464`. `deploy/alertmanager/alertmanager.yml` sends every alert to a
receiver that sends nothing, until an operator names one; an email one is there, commented
out. CI's `deploy-config` job checks both files and runs the rules' tests, each alert firing
and staying quiet at each window (a second file evaluates every minute, to test the five
minutes the cause alerts wait), with the tools from the pinned images:

```bash
PROMETHEUS=prom/prometheus:v3.15.1@sha256:fa3302279710be2f21a8301ec17a8b4f2301fd829bd113839b3b6b02b6f191a2
docker run --rm -v "$PWD/deploy/prometheus:/p:ro" --entrypoint promtool "$PROMETHEUS" test rules /p/rules.test.yml /p/rules.causes.test.yml
```

## Capacity planning

Measured on 2026-10-23 on this laptop: an Intel Core i7-1255U (12 threads), 15 GB of RAM,
no GPU, with Qdrant v1.19.2 in Docker on the same machine and Ollama idle. Retrieval is
timed by a script, ingestion by `rag-ingest` itself.

```bash
docker compose up -d qdrant
uv run python scripts/bench_retrieval.py   # a few minutes; exit 1 if a target is missed
```

The script fills a scratch collection, `bench_s3_7`, with 100,000 points, times its searches
and deletes it, on Ctrl-C too; it never writes the `rag_qa` alias or its generations. Qdrant
holds about 0.4 GB more while it runs. `--cleanup` deletes a collection a killed run left.
It warns when Ollama holds a model, whose CPU would skew the timings.

### Retrieval at 100k chunks

The target is retrieval at p95 under 300 ms, over up to 100k chunks. The script times the
query's embedding plus an exact search at k=20, the reranker's candidates, which is stricter
than the target's k=10. The points are random unit vectors of the embedder's 384
dimensions, with keyword vectors of texts resampled from the index's chunks: a search costs
the same whatever the vectors mean. It asks 200 questions: the 25 golden ones, and 175 from
templates over the corpus's phrases. The rerank is left out; the next table has it.

| Search | p50 | p95 | max |
| --- | --- | --- | --- |
| dense | 26.6 ms | 29.7 ms | 34.3 ms |
| hybrid (prefetch 40, rrf_k 60) | 31.5 ms | 38.0 ms | 46.3 ms |

**Held**, by a factor of about eight. An earlier run the same day gave 28.2 ms and 35.1 ms
at p95.

### The first answer event

The target is the `sources` event at p95 under 2 s, with the model idle. That event waits
for the retrieval and the rerank of its 20 candidates. The script times both through the
pipeline's own code, on the index in use (1,708 chunks), over the 25 golden questions.

| Run | p50 | p95 | max |
| --- | --- | --- | --- |
| first | 1.45 s | 2.09 s | 2.11 s |
| second | 1.46 s | 2.02 s | 2.09 s |

**Missed, narrowly, in both runs**, so the script exits 1 today. Nearly all of the time is
the rerank: the cross-encoder scores 20 chunks on the CPU, where the search takes about
30 ms. Fewer candidates or a smaller reranker would be faster, but each changes the
answers, so each is a tier-2 decision ([Evaluation](#evaluation)) rather than a setting to
tune here. With Ollama busy, the rerank slows too. In the API, `rag_sources_seconds` keeps
measuring this.

### Ingestion

`rag-ingest --rebuild` of the sample corpus, logged as JSON lines:

| Phase | Work | Time | Rate |
| --- | --- | --- | --- |
| load | 3 PDFs, 561 pages, split into 1,708 chunks | 34.7 s | 16.2 pages/s |
| embed | the 1,708 chunks' dense vectors (the shipped config sets no sparse encoder) | 70.7 s | 24.2 chunks/s |
| write | 1,708 points into a new index version, then the alias switch | 0.63 s | 2,695 points/s |

The embed time leaves out loading the model. Every run's summary ends with its own rates,
for the phases that ran. Embedding is the bottleneck: at this rate 100k chunks take about
70 minutes on this CPU, which is the work a GPU notebook does faster
([GPU embeddings](#gpu-embeddings-colab--kaggle)).

## Known limitations

- **Answers can misstate facts.** In testing, retrieval found the right passages, but the
  7B model sometimes attributed numbers to the wrong item, or filled a gap in the
  retrieved text with an invented detail. Tier 2 measures faithfulness (0.908 on the
  golden set), but its local judge is lenient: a hand check found it scoring two such
  answers as faithful. Check important answers against the cited pages.
- **"Sources" shows what was retrieved, not what was used.** Retrieval always returns five
  chunks, so even a refusal lists sources. The reranker has a relevance cutoff,
  `min_score`, which stays off until it is tuned against the evaluation.
- **Stopping an answer does not free Ollama at once.** Ctrl-C (or closing the HTTP
  connection) stops generation. If it lands while the model is still reading the prompt,
  Ollama finishes that step first, and your next question waits behind it: about 2.5
  minutes on a laptop CPU in the v0.3 run, and up to 4 minutes in an earlier test where
  Ollama ran on 2 threads with little free memory. Meanwhile Ollama holds most of the CPU,
  so the next question's retrieval is slow too: 7 seconds rather than under 1 in the v0.3
  run.
- **Latency.** On CPU, answers take minutes, not seconds. The long-term target of under
  2 seconds to the first word needs GPU serving.
- **A short outage can close the API for 30 seconds.** After three failed attempts in a
  row, a service is not asked again for 30 s, so a Qdrant restart of a few seconds can
  refuse questions (`503`, with `Retry-After`) for that long. That is the circuit breaker's
  trade: a dead service costs a fast refusal rather than a timeout per question.
- **The config is trusted like code.** The `_target_` allowlist limits which classes a
  config can build, not the arguments it passes them. A config that sets
  `trust_remote_code` anywhere is refused at load, since that runs Python from someone
  else's model repository. Other arguments are not checked, so only use config files you
  wrote or reviewed. Nothing in an HTTP request can choose or change a component.

## Project layout

```text
config.yaml        component library + pipeline assembly
compose.yaml       Qdrant, the vector store (`docker compose up -d qdrant`)
.env.example       the variables a shell sets, names only: copy it to .env (not tracked)
corpus/            your documents; everything in here gets ingested
var/               paths.state: the writer lock, the ingest jobs' database and the API keys
                   file (not tracked)
backups/           paths.backups: rag-backup's snapshots of the index (not tracked)
src/rag_qa/
  config.py        loads config.yaml and resolves its paths
  schema.py        what a valid config is; checked at load
  settings.py      the RAG_* environment overrides
  registry.py      builds objects from `_target_` entries, within an import allowlist
  components.py    builds the pipeline's loaders, splitter, embedder and LLM, and the hosted
                   fallback
  resilience.py    circuit breakers, retries and deadlines for Qdrant, Ollama and the
                   fallback
  loaders.py       PDF, DOCX and text loaders
  rerankers.py     the cross-encoder that rescores retrieved chunks
  sparse.py        the BM25 encoder that writes hybrid retrieval's keyword vectors
  manifest.py      what each index version holds: file hashes, the embedder, chunk counts
  vectorstore.py   the only module that talks to Qdrant: index versions, the alias
                   switch, recovery, exact search, and the fusion of hybrid search
  ingest.py        the rag-ingest command: updates the index with what changed
  backup.py        the rag-backup command: snapshots of the index, and restoring one
  writer_lock.py   the lock that lets one of those two write at a time
  chain.py         the retrieval and answer chain (LangChain LCEL)
  cli.py           the rag-query command
  answering.py     one answer as a stream of events, for the CLI, the API and evaluation
  observability/   structured logs for every command, the metrics rag-serve serves, and the
                   traces sent to a collector when one is named
  api/             the rag-serve command: the HTTP API, its keys and limits, its ingest jobs
                   and its checks; and the rag-keys command
  evaluation/      the rag-eval command: retrieval scores (tier 1), and generation
                   scored by RAGAs offline, then checked against the floors (tier 2)
eval/              the golden set, the floors, the judge's Modelfile and the committed
                   tier-2 run
deploy/            Prometheus's config and alert rules, with the rules' tests, and
                   Alertmanager's config
scripts/           fetch_dataset.py, a standalone helper that downloads a Hugging Face
                   dataset to downloads/, never into a corpus; bench_retrieval.py, the
                   retrieval benchmark behind Capacity planning
tests/             the test suite, including one regression case per Phase 0 bug
docs/              specification, architecture, workflow and decision records
stories/           the delivery board and a record of each change
```

## Development

The test suite is hermetic: no Ollama, no model download, no network, and no Qdrant
server: each test gets its own in-memory Qdrant. The few tests that only a real server can
settle are marked `qdrant_server` and skipped unless `RAG_TEST_QDRANT_URL` names one. Give
them a throwaway server, the image compose pins, with no key:

```bash
docker run -d --rm --name qdrant-test -p 127.0.0.1:16333:6333 \
  qdrant/qdrant:v1.19.2-unprivileged@sha256:efb96a9425a90d2d5a1a0a474156280df1892dcdf1af3e8515bd2589b1bfd88b
RAG_TEST_QDRANT_URL=http://127.0.0.1:16333 uv run pytest -m qdrant_server
docker stop qdrant-test
```

Each works under a random collection name of its own, and removes it afterwards. They upload
and delete, so the run stops at once if the server requires a key or holds the alias `rag_qa`,
as a real one does. Every other test finds a closed port where the index would be. CI
(`.github/workflows/ci.yml`) runs on every pull request, every push to `main` and every
release tag. Its `check` job runs these gates, and each one blocks:

```bash
uv run ruff check                       # lint
uv run ruff format --check              # formatting; `uv run ruff format` fixes it
uv run mypy                             # types
uv run pytest --cov=rag_qa              # tests, with an 80% coverage floor
uv run rag-eval check                   # tier 2: the committed run is fresh and meets its floors
(                                       # known vulnerabilities, as CI's Audit step
  set -o pipefail
  uv pip freeze --python .venv --exclude-editable \
    | sed 's/^\(torch==.*\)+cpu$/\1/' > /tmp/audit.txt &&
  test -s /tmp/audit.txt
) && uv run --no-sync pip-audit --no-deps --disable-pip -r /tmp/audit.txt
```

The audit reads the installed packages rather than running a plain `pip-audit`, which
would skip torch: the CPU build's `+cpu` version label does not exist on PyPI. Each
guard stops a pass that audited nothing:

- `pipefail` makes a failed freeze fail the whole step;
- `test -s` rejects an empty list, for which `pip-audit` reports "No known
  vulnerabilities";
- `--python .venv` errors when there is no project environment, instead of freezing
  whatever other Python uv finds.

The parentheses keep `pipefail` out of your shell. CI also fails if the installed torch
is not the CPU build.

The code was formatted once, in a single commit that `.git-blame-ignore-revs` names, so
that `git blame` can skip it. GitHub's blame view reads that file. For a local
`git blame` to skip it too, run this once per clone:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

`check` also audits the `eval` extra, which tier 2's scoring installs, from the lock alone:

```bash
(
  set -o pipefail
  uv export --no-dev --extra eval --no-emit-project --no-hashes --frozen \
    | grep -v "sys_platform == 'darwin'" | sed 's/^\(torch==[^ ;]*\)+cpu/\1/' > /tmp/audit-eval.txt &&
  test -s /tmp/audit-eval.txt
) && uv run --no-sync pip-audit --no-deps --disable-pip -r /tmp/audit-eval.txt   # + ci.yml's ignores
```

An ignore is allowed only for an advisory with no fixed release, with its reason and date
beside it in `ci.yml`. There is one exception (STATUS.md, caveat 37), and it ends on 2027-01-20 at
the latest: pypdf's, whose fixed releases change the chunks.

CI's second job, `eval-retrieval`, starts Qdrant as a service, ingests the corpus into
it, runs tier 1 against its floors, and runs the `qdrant_server` tests. It downloads the
two models from Hugging Face and caches them, and on a cache hit it runs offline. When it
is red and `check` is green, retrieval quality moved, not the code.

`deploy-config` checks Prometheus's and Alertmanager's files, runs the alert rules' tests
([Alerts](#alerts)), and resolves `compose.yaml` with `.env.example`. `container` builds the
image as compose does, runs it once as compose runs it (read-only, under another uid, behind
an init: liveness `200`, the health check `healthy`, every log line JSON, `143` on a
SIGTERM), then scans it and the repository with Trivy:

- **Trivy runs as its release binary,** checked against the sha256 in `ci.yml`, never through
  a third-party action;
- **an advisory with a fixed release fails the job** unless `.trivyignore.yaml` states why it
  stands, until its date.

**Once a week,** on Mondays, the whole workflow runs on `main`, so an advisory published
since the last pull request turns it red. That run also scans every pinned third-party image
(`scan-images`), under the same rule: their dated ignores are `.trivyignore.images.yaml`'s, and
an expiry means bumping the pin or stating again why it stands. `gh workflow run CI` runs it by
hand.

## Roadmap

| Release | Phase | Adds |
| --- | --- | --- |
| v0.1 | 0 | Runs end to end |
| v0.2 | 1 | Validated config, allowlisted `_target_` imports, own loaders, exit codes, tests and CI |
| v0.3 | 2 | HTTP API with streaming, reranking, incremental ingestion, two evaluation gates (this release) |
| v1.0 | 3 | Production vector store, hybrid search, tracing, containers |

The full plan is in [docs/SRS.md](docs/SRS.md), section 12. Image and other multi-modal
ingestion are recorded there as future extension points, not yet scheduled.

## Contributing

Issues and pull requests are welcome. Changes follow a one-story-per-change workflow,
described in [docs/WORKFLOW.md](docs/WORKFLOW.md).

## License

Distributed under the MIT License.
