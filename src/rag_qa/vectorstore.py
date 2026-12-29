"""The vector store: the only module that talks to Qdrant (ARCHITECTURE.md §3.1, DEC-19).

The Phase 3 seam (§0.5). Nothing else imports ``qdrant_client`` (``tests/test_architecture.py``),
so every error the client raises is translated here: :class:`StoreUnavailableError` when
Qdrant cannot be reached or refuses us, :class:`GenerationGoneError` when the generation a
search names has been deleted, :class:`StoreError` for any other answer. The other modules
catch those.

**Generations behind an alias.** A store's ``collection`` names an alias. Each version of
the index is a collection of its own, a *generation*, named
``<collection>--gen-<UTC stamp with microseconds>-<8 hex>``, so names sort in the order
they were made. :func:`write_generation` builds the next one in full, alongside the live
one, which is only ever read:

1. create it: one dense vector, ``dense``, by cosine; a payload index on
   ``metadata.source``; the manifest in its metadata, beside ``complete: false``;
2. copy the live generation's points into it, without the deleted ones;
3. upsert the new points, waiting for each batch, then check the count;
4. mark it ``complete: true``;
5. switch the alias to it in one ``update_collection_aliases`` call, which deletes and
   creates the alias together. Qdrant applies alias actions atomically, so a reader finds
   the old generation or the new one, never neither and never half of one.

A crash before step 5 publishes nothing. :func:`recover`, run under the writer lock at the
start of every ingestion and after every switch, keeps the alias's target and the newest
complete generation older than it, for readers still on it, and deletes the rest.

**Readers bind to a generation**, never to the alias: :func:`retriever` searches the one
its caller resolved, so a switch between the check and the search cannot mix two. The
previous generation survives one more switch; a search whose generation has gone raises
:class:`GenerationGoneError`, and the caller resolves the alias again
(:mod:`rag_qa.chain`).

**Every cut is ours.** Search is exact (``SearchParams(exact=True)``), and where points tie
at a limit, the server keeps a set that depends on the collection's layout, which changes
with the insertion order and across restarts (design review 2). So :func:`search` asks for
more than it needs, widens the request while the point at the cut ties the last one
fetched, then orders by score and point ID itself, and cuts.

**Hybrid retrieval, fused by us** (DEC-20, S3-5). A generation written with a sparse encoder
holds a second named vector, ``bm25``, whose IDF Qdrant applies (:mod:`rag_qa.sparse`). A
hybrid retriever runs two searches, dense and sparse, each cut to ``prefetch`` by the rule
above, and :func:`fuse` merges them by reciprocal rank fusion with an explicit ``rrf_k``,
ordered by score, then point ID. Qdrant's own fusion is not used: it breaks no ties, and
each of its prefetches would cut its own list by the collection's layout.

**A ``sources`` filter** limits every search to the named corpus documents: a ``MatchAny``
on ``metadata.source``, which each generation indexes.

**The manifest lives in the generation's metadata**, under one key and written whole, so
no stale field can survive a merge (Qdrant merges top-level metadata keys, and replaces a
nested object whole). It is read once per generation, never on a hot path:
``GET /collections/{name}`` returns all of it, and a request is limited to 32 MiB.

**Every request is retried while it fails transiently, behind the store's breaker** (NFR-6,
DEC-21, S3-6). :func:`_call` makes each one: up to three attempts when Qdrant gave no answer
(refused, reset, timed out) or answered that it cannot serve just now (5xx, 429), each
attempt through :attr:`QdrantStore.breaker`, which refuses every attempt for a while once
three in a row have failed. A retrieval's attempts share one deadline,
:attr:`QdrantStore.deadline_s`, since the API holds its retrieval lock throughout
(:mod:`rag_qa.resilience`), and each request inside it is given only what is left, at least
:data:`REQUEST_FLOOR_S`, from its connection to its last byte (:func:`within_deadline`, S3-9).
So a retrieval waits for Qdrant at most ``deadline_s`` plus that floor, whatever Qdrant does;
only a host name's lookup, which takes no timeout, is outside it. What a repeat counts as done,
checked on Qdrant 1.19.2:

- reads, upserts (uuid5 IDs, so a repeat writes the same points), the ``complete`` flag (a
  merge) and the alias switch (a delete and a create in one request) are repeated as they
  are;
- a create whose answer was lost may have created the collection, and a repeat would answer
  409: on a retry, finding our uniquely named collection listed counts as done;
- a delete that finds nothing returns ``False``, and counts as done;
- a 404 for a generation is never repeated: it is :class:`GenerationGoneError`;
- a snapshot is never retried (S3-10): a repeat would leave a second one on the server, and
  an upload repeated under a name the first one took would replace its data in place.

**Snapshots** (DEC-25, S3-10), for :mod:`rag_qa.backup`. :func:`snapshot` downloads a
generation, which is never written again once published, so its snapshot is consistent.
:func:`restore` uploads one as a new generation and switches the alias to it. Three traps of
the server's (checked on 1.19.2) shape them: an upload to a name that exists, an alias's
included, replaces that collection's data in place; a snapshot file outlives its collection
and cannot be listed once it has gone, so :func:`recover` deletes a generation's snapshots
first; and an upload leaves a full copy among the new collection's snapshots. They ask through
a client of their own, with :data:`SNAPSHOT_TIMEOUT_S`, and outside the breaker, which guards
the requests answers depend on.
"""

import hashlib
import itertools
import json
import logging
import math
import os
import re
import secrets
import socket
import ssl
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Final

import httpcore
from httpx import Client, HTTPError, Request, Response
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from opentelemetry.semconv.attributes.db_attributes import DB_COLLECTION_NAME, DB_SYSTEM_NAME
from opentelemetry.trace import SpanKind
from pydantic import ConfigDict, SecretStr
from qdrant_client import QdrantClient, models
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag_qa import resilience
from rag_qa.manifest import Manifest, ManifestError, manifest_payload, parse_manifest
from rag_qa.observability import tracing
from rag_qa.resilience import BreakerOpenError, CircuitBreaker, DeadlineError
from rag_qa.schema import SEARCH_TYPES, collection_problem
from rag_qa.settings import StoreSettings
from rag_qa.sparse import Bm25Encoder, SparseVector

logger = logging.getLogger(__name__)

#: What to try when Qdrant cannot be reached, shown under the error.
QDRANT_HINT: Final = "Is Qdrant running? docker compose up -d qdrant"
#: What to check when something answers at the store's URL, but not as Qdrant does.
URL_HINT: Final = (
    "Check RAG_QDRANT_URL, or the url of the config's vector store: it names Qdrant's "
    "REST API, such as http://localhost:6333"
)

#: What :func:`live_index` says when there is no index at all, as against one that cannot
#: be used: the query side tells "run rag-ingest first" from "re-run rag-ingest" by it.
NO_INDEX: Final = "there is no index yet"

#: A generation's dense vector, the embedder's.
VECTOR: Final = "dense"
#: Its sparse vector, the BM25 encoder's (DEC-20): only in a generation whose manifest has a
#: sparse record.
SPARSE: Final = "bm25"
#: The payload key a ``sources`` filter matches, which every generation indexes.
SOURCE_KEY: Final = "metadata.source"
#: The metadata keys: the manifest, written whole, and whether the generation is complete.
MANIFEST_KEY: Final = "manifest"
COMPLETE_KEY: Final = "complete"
#: Between the alias and the stamp in a generation's name. A collection name has no hyphen
#: (:data:`rag_qa.schema.COLLECTION_NAME`), so a generation's name parses one way only.
SEPARATOR: Final = "--gen-"
#: Generation stamps sort in the order they were made. Microseconds, because a second
#: cannot order several runs made in one.
_STAMP: Final = "%Y%m%dT%H%M%S%fZ"
#: Points per upsert or scroll request: far below the 32 MiB request limit at 384
#: dimensions and a chunk of text each.
BATCH: Final = 256
#: The oldest server with collection metadata, where the manifest lives (Qdrant 1.16).
MIN_SERVER: Final = (1, 16)
#: How many points beyond the cut a search asks for first (:func:`search`).
CUT_MARGIN: Final = 10
#: The least time, in seconds, a request made inside a retrieval's deadline is given, however
#: little of it is left (:func:`within_deadline`, :func:`_request_timeout`). A read that
#: answers in milliseconds then still succeeds late in a slow retrieval, as under caveat 26's
#: CPU contention, and a deadline bounds a retrieval at ``deadline_s`` plus this (S3-9).
REQUEST_FLOOR_S: Final = 1
#: How long, in seconds, one snapshot request may go without an answer (S3-10): the server
#: writes or reads the whole generation before it answers, where ``timeout_s`` is a search's.
SNAPSHOT_TIMEOUT_S: Final = 600.0
#: When the request being sent must end, by ``time.monotonic()``; ``None`` outside a deadline.
#: Set by :func:`within_deadline` and read by :class:`_BoundedBackend`, in the same thread.
_REQUEST_ENDS: ContextVar[float | None] = ContextVar("request_ends", default=None)


class StoreError(Exception):
    """Qdrant answered, but not as the store needs. The message says what it said."""

    #: Set on the error of an alias switch that could not be read back either: the server may
    #: have applied it, so nobody may say that nothing was published.
    outcome_unknown: bool = False


class StoreUnavailableError(StoreError):
    """Qdrant cannot be reached, did not answer in time, or refused the request. Every
    command stops on it with exit 2 and :data:`QDRANT_HINT`, having published nothing."""


class GenerationGoneError(StoreError):
    """The generation a search named has been deleted: two switches pruned it, or someone
    did by hand. Its reader resolves the alias again; the search is never retried as is."""


def connect(url: str, api_key: SecretStr | None, timeout_s: float) -> QdrantClient:
    """A client for the server at ``url``. Builds no connection and sends no request.

    The tests replace this function, so ingestion and the query side share one in-memory
    client. ``check_compatibility`` is off: it asks the server for its version in a thread
    of its own at construction, and warns when Qdrant is down, before any command could
    say so properly. :meth:`QdrantStore.check` asks instead. Every request it sends inside a
    retrieval's deadline is bounded by it (:func:`within_deadline`).
    """
    client = QdrantClient(
        url=url,
        api_key=None if api_key is None else api_key.get_secret_value(),
        timeout=math.ceil(timeout_s),
        check_compatibility=False,
    )
    client.http.client.add_middleware(within_deadline(timeout_s))
    _bound_operations(client.http.client._client)
    return client


def within_deadline(
    timeout_s: float,
) -> Callable[[Request, Callable[[Request], Response]], Response]:
    """The REST client's middleware that bounds each request by the deadline in force (S3-9).

    qdrant-client 1.19.1's ``get_aliases``, ``get_collection(s)`` and ``info`` take no
    timeout of their own, so inside a retrieval each attempt could run the client's whole
    ``timeout_s``, past ``deadline_s`` (20.2 s under a 15 s deadline, against a Qdrant that
    accepts and never answers: the backlog line). Inside a :func:`~rag_qa.resilience.deadline`
    this gives every request what is left of it, but never less than :data:`REQUEST_FLOOR_S`
    nor more than ``timeout_s``; outside one it changes nothing. httpx takes a request's
    timeouts from its ``timeout`` extension (``httpx/_client.py``), which ``build_request`` has
    set to the client's own by the time a middleware sees it.

    Those timeouts are per phase, and the read's starts again with every piece received, so
    alone they bound no request: a slow connection left the read a full timeout more, and an
    answer sent a byte at a time never ended (S3-9's first review). So this also sets the one
    time the request must end by, which :class:`_BoundedBackend` holds each operation to.
    """

    def middleware(request: Request, call_next: Callable[[Request], Response]) -> Response:
        left = resilience.remaining()
        if left is not None:
            bound = max(REQUEST_FLOOR_S, min(timeout_s, left))
            request.extensions = {
                **request.extensions,
                "timeout": {"connect": bound, "read": bound, "write": bound, "pool": bound},
            }
        ends = _REQUEST_ENDS.set(None if left is None else time.monotonic() + bound)
        try:
            return call_next(request)
        finally:
            _REQUEST_ENDS.reset(ends)

    return middleware


def _within_request(timeout: float | None, expired: type[Exception]) -> float | None:
    """``timeout``, or what is left of the request being sent when that is less. Raises
    ``expired``, the operation's own timeout error, when nothing is left."""
    ends = _REQUEST_ENDS.get()
    if ends is None:
        return timeout
    left = ends - time.monotonic()
    if left <= 0:
        raise expired("the time for the whole request has passed")
    return left if timeout is None else min(timeout, left)


class _BoundedStream(httpcore.NetworkStream):
    """A connection whose every operation ends by the request's own end (:func:`_within_request`).
    One connection serves many requests, so the end is looked up at each operation."""

    def __init__(self, stream: httpcore.NetworkStream) -> None:
        self._stream = stream

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._stream.read(max_bytes, _within_request(timeout, httpcore.ReadTimeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        # httpcore's own loop gives each partial send this timeout. A request inside a deadline
        # is a few KB, which the socket's buffer takes in one.
        self._stream.write(buffer, _within_request(timeout, httpcore.WriteTimeout))

    def close(self) -> None:
        self._stream.close()

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.NetworkStream:
        left = _within_request(timeout, httpcore.ConnectTimeout)
        return _BoundedStream(self._stream.start_tls(ssl_context, server_hostname, left))

    def get_extra_info(self, info: str) -> Any:
        return self._stream.get_extra_info(info)


class _BoundedBackend(httpcore.NetworkBackend):
    """httpcore's network backend, held to the end :func:`within_deadline` set for the request.
    Outside a deadline it passes everything through."""

    def __init__(self, backend: httpcore.NetworkBackend) -> None:
        self._backend = backend

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.NetworkStream:
        """Connect to ``host``. Inside a deadline its addresses are tried in turn, each with an
        equal share of what is left: ``socket.create_connection`` would give each the whole."""

        def connect_to(address: str, timeout: float | None) -> httpcore.NetworkStream:
            return _BoundedStream(
                self._backend.connect_tcp(address, port, timeout, local_address, socket_options)
            )

        if _REQUEST_ENDS.get() is None:
            return connect_to(host, timeout)
        try:
            found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as e:
            raise httpcore.ConnectError(str(e)) from e
        addresses = list(dict.fromkeys(str(entry[4][0]) for entry in found))
        for waiting, address in zip(range(len(addresses), 1, -1), addresses, strict=False):
            left = _within_request(timeout, httpcore.ConnectTimeout)
            try:
                return connect_to(address, None if left is None else left / waiting)
            except (httpcore.ConnectError, httpcore.ConnectTimeout):
                continue
        return connect_to(addresses[-1], _within_request(timeout, httpcore.ConnectTimeout))

    def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.NetworkStream:
        left = _within_request(timeout, httpcore.ConnectTimeout)
        return _BoundedStream(self._backend.connect_unix_socket(path, left, socket_options))

    def sleep(self, seconds: float) -> None:
        self._backend.sleep(seconds)


def _bound_operations(http: Client) -> None:
    """Put :class:`_BoundedBackend` under ``http``'s connection pools, a proxy's from the
    environment included.

    httpx 0.28.1 has no public way to name a network backend, and a transport of our own would
    drop the environment's proxies, so this reaches into its pools. A release that renames them
    fails here, at the first :func:`connect`, never silently.
    """
    for transport in (http._transport, *http._mounts.values()):
        if transport is not None:  # None: a host the environment's NO_PROXY names
            pool: Any = transport._pool  # type: ignore[attr-defined]
            pool._network_backend = _BoundedBackend(pool._network_backend)


class QdrantStore:
    """The index's home: a Qdrant server, and the alias that names the live generation.

    The ``_target_`` of ``components.vector_stores.qdrant`` (``rag_qa.components.build_store``).
    ``RAG_QDRANT_URL`` and ``RAG_QDRANT_COLLECTION`` override ``url`` and ``collection``,
    and the API key comes from ``RAG_QDRANT_API_KEY`` only, never from a config file (§9).
    Building one sends no request; :meth:`check` does. ``client`` is for tests.

    ``timeout_s`` bounds each request; ``deadline_s`` bounds all the attempts one retrieval
    makes, retries included (DEC-21). :attr:`breaker` guards every request this store sends,
    so the API's one store has one breaker, which ``GET /v1/health`` reports.
    """

    def __init__(
        self,
        url: str,
        collection: str,
        timeout_s: float = 10.0,
        deadline_s: float = 15.0,
        *,
        client: QdrantClient | None = None,
    ) -> None:
        settings = StoreSettings()
        self.url = settings.url or url
        self.collection = settings.collection or collection
        problem = collection_problem(self.collection)
        if problem is not None:
            raise ValueError(problem)
        if not timeout_s > 0:
            raise ValueError(f"timeout_s must be a positive number of seconds, not {timeout_s}")
        if not deadline_s > 0:
            raise ValueError(f"deadline_s must be a positive number of seconds, not {deadline_s}")
        self.timeout_s = timeout_s
        self.deadline_s = deadline_s
        self.breaker = CircuitBreaker("Qdrant")
        self.client = (
            client if client is not None else connect(self.url, settings.api_key, timeout_s)
        )

    def __repr__(self) -> str:  # never the key
        return f"QdrantStore(url={self.url!r}, collection={self.collection!r})"

    @property
    def where(self) -> str:
        """The index, named for a message: ``the Qdrant collection 'rag_qa' at <url>``."""
        return f"the Qdrant collection {self.collection!r} at {self.url}"

    def check(self) -> None:
        """Ask the server for its version: every command's first step (DEC-19).

        Raises :class:`StoreUnavailableError` when it cannot be reached or refuses us, when
        what answers is not Qdrant's API (a wrong URL, :data:`URL_HINT`), or when it is
        older than :data:`MIN_SERVER`, which has no collection metadata.
        """
        with _as_qdrant(self):
            version = _call(self, self.client.info).version
        parts = tuple(int(part) for part in re.findall(r"\d+", version)[:2])
        if parts < MIN_SERVER:
            raise StoreUnavailableError(
                f"Qdrant at {self.url} is version {version}, but the index needs "
                f"{'.'.join(map(str, MIN_SERVER))} or newer (collection metadata)"
            )
        # The other half of "can we use it": a key Qdrant refuses shows here, not mid-run.
        with _as_qdrant(self):
            _call(self, self.client.get_aliases)

    def alias_target(self) -> str | None:
        """The collection the alias names now, or ``None`` when there is no alias.

        One small request (``GET /aliases``), cheap enough for the API to make on every
        request and ``rag-query`` before every question (DEC-19).
        """
        aliases = _call(self, self.client.get_aliases).aliases
        return next((a.collection_name for a in aliases if a.alias_name == self.collection), None)

    def close(self) -> None:
        """Close the client's connections."""
        self.client.close()


@contextmanager
def _translated(
    store: QdrantStore, generation: str | None = None, *, retried: bool = True
) -> Iterator[None]:
    """Turn the client's errors into this module's, worded for the person running the command.

    A 404 becomes :class:`GenerationGoneError` when ``generation`` names what was asked for.
    The store's breaker refusing a request, and a retrieval's deadline passing, are
    :class:`StoreUnavailableError` too, so every caller stops on them as on Qdrant down.
    """
    try:
        yield
    except BreakerOpenError as e:
        raise StoreUnavailableError(f"{e}. {QDRANT_HINT}") from e
    except DeadlineError as e:
        raise StoreUnavailableError(
            f"Qdrant at {store.url} did not answer within {store.deadline_s:g} s, the time one "
            f"retrieval may take, retries included"
        ) from e
    except ResourceExhaustedResponse as e:  # a 429 with Retry-After: Qdrant's rate limits
        raise StoreUnavailableError(
            f"Qdrant at {store.url} is refusing requests for now ({e}); ask again in "
            f"{e.retry_after_s} s"
        ) from e
    except ResponseHandlingException as e:  # refused, reset, timed out: no answer at all
        if resilience.classify(e.source) == resilience.TIMEOUT:
            # Up but slow, or a request lost on the way: "Is Qdrant running?" would point
            # the wrong way (S3-3's backlog line).
            raise StoreUnavailableError(
                f"Qdrant at {store.url} did not answer in time ({type(e.source).__name__})"
                f"{', after its retries' if retried else ''}. It may be busy or still "
                f"starting: docker compose ps qdrant shows whether it runs"
            ) from e
        raise StoreUnavailableError(
            f"cannot use Qdrant at {store.url} ({type(e.source).__name__}: {e.source}). "
            f"{QDRANT_HINT}"
        ) from e
    except UnexpectedResponse as e:
        if e.status_code in (401, 403):
            raise StoreUnavailableError(
                f"Qdrant at {store.url} refused the request ({e.status_code}): check "
                f"RAG_QDRANT_API_KEY"
            ) from e
        if e.status_code == 404 and generation is not None:
            raise GenerationGoneError(f"the index generation {generation} is gone") from e
        raise StoreError(
            f"Qdrant at {store.url} answered {e.status_code}: {_server_error(e)}"
        ) from e


def _transient(error: BaseException) -> bool:
    """Whether a failed request is worth repeating as it is: Qdrant gave no answer (refused,
    reset, timed out), or answered that it cannot serve it just now (5xx, 429)."""
    if isinstance(error, ResponseHandlingException):
        return resilience.classify(error.source) in (resilience.CONNECTION, resilience.TIMEOUT)
    if isinstance(error, UnexpectedResponse):
        status = error.status_code
        return status is not None and (status == 429 or status >= 500)
    return isinstance(error, ResourceExhaustedResponse)


def _call[T](store: QdrantStore, request: Callable[[], T], *, generation: str | None = None) -> T:
    """``request``, one request to Qdrant, retried while it fails transiently (DEC-21).

    Up to :data:`~rag_qa.resilience.QDRANT_ATTEMPTS` attempts, each through the store's
    breaker: an open one refuses the attempt, which ends the loop. None starts once the
    :func:`~rag_qa.resilience.deadline` in force has passed, and none waits past it. Every
    request here may be repeated as it is, except a create, which its caller checks (the
    module docstring). The last error is translated by :func:`_translated`.
    """

    def attempt() -> T:
        left = resilience.remaining()
        if left is not None and left <= 0:
            raise DeadlineError("the deadline passed before this request was sent")
        tried = store.breaker.allow()
        try:
            result = request()
        except Exception as e:
            if _transient(e):
                tried.failed()
            else:  # it answered: a refusal, a 404, an answer that is not Qdrant's
                tried.succeeded()
            raise
        except BaseException:  # a Ctrl-C: nothing learned about Qdrant
            tried.abandoned()
            raise
        tried.succeeded()
        return result

    with _translated(store, generation):
        return resilience.retrying(resilience.QDRANT_ATTEMPTS, _transient)(attempt)


def _request_timeout(store: QdrantStore) -> int | None:
    """A search's timeout inside a retrieval: the store's own, or what is left of the
    retrieval's deadline when that is less, in whole seconds (at least
    :data:`REQUEST_FLOOR_S`). ``None`` outside one, for the client's own.

    qdrant-client 1.19.1 sends a request's ``timeout`` to the server, which stops its search
    there, and bounds the HTTP request by it too (``http/api_client.py``); the request's own
    bound is then :func:`within_deadline`'s, as for every other request.
    """
    left = resilience.remaining()
    if left is None:
        return None
    return max(REQUEST_FLOOR_S, math.ceil(min(store.timeout_s, left)))


@contextmanager
def _as_qdrant(store: QdrantStore) -> Iterator[None]:
    """:func:`_translated`, for :meth:`QdrantStore.check`, where any answer but Qdrant's
    means a store that cannot be used. A wrong URL can reach another server: a path Qdrant
    does not serve (a 404), or another service on the port (a body that is not Qdrant's
    JSON). Every command must stop on it with exit 2 and a hint, never a traceback (S3-2's
    second review)."""
    try:
        with _translated(store):
            yield
    except StoreUnavailableError as e:
        source = getattr(e.__cause__, "source", None)
        if isinstance(source, ValueError):  # JSON of another shape: the client wraps it
            raise _not_qdrant(store, source) from e
        raise
    except StoreError as e:  # an HTTP answer Qdrant does not give to these requests
        raise StoreUnavailableError(f"{e}. {URL_HINT}") from e
    except ValueError as e:  # a body that is not JSON at all: the client does not wrap it
        raise _not_qdrant(store, e) from e


def _not_qdrant(store: QdrantStore, error: ValueError) -> StoreUnavailableError:
    """The refusal of an answer that is not Qdrant's, with the error's first line only:
    pydantic's runs to many."""
    shown = str(error).splitlines()[0] if str(error) else ""
    return StoreUnavailableError(
        f"{store.url} does not answer as Qdrant does ({type(error).__name__}: {shown}). {URL_HINT}"
    )


def _server_error(error: UnexpectedResponse) -> str:
    """The server's own error text, from its JSON body, or the HTTP reason."""
    try:
        return str(json.loads(error.content)["status"]["error"])
    except (ValueError, KeyError, TypeError):
        return error.reason_phrase or "no reason given"


# ---- names --------------------------------------------------------------------------------


def generation_pattern(store: QdrantStore) -> re.Pattern[str]:
    """The names of ``store``'s generations; group 1 is the stamp."""
    return re.compile(re.escape(store.collection + SEPARATOR) + r"(\d{8}T\d{12}Z)-[0-9a-f]{8}")


def _next_stamp(store: QdrantStore, live: str | None) -> str:
    """A stamp for a new generation, sorting after the live one's even if the clock has
    stepped back: recovery keeps "the newest generation older than the live one" by name,
    so a new generation that sorted first would cost the previous one its place."""
    stamp = datetime.now(UTC).strftime(_STAMP)
    found = generation_pattern(store).fullmatch(live) if live else None
    if found is not None and found.group(1) >= stamp:
        after = datetime.strptime(found.group(1), _STAMP).replace(tzinfo=UTC)
        stamp = (after + timedelta(microseconds=1)).strftime(_STAMP)
    return stamp


def _collections(store: QdrantStore) -> set[str]:
    """Every real collection on the server. Aliases are not listed: ``get_collections``
    omits them, where ``collection_exists`` resolves an alias to its target."""
    return {c.name for c in _call(store, store.client.get_collections).collections}


def _generations(store: QdrantStore) -> list[str]:
    """``store``'s generations, oldest first."""
    pattern = generation_pattern(store)
    return sorted(name for name in _collections(store) if pattern.fullmatch(name))


# ---- what is published ---------------------------------------------------------------------


def in_the_way(store: QdrantStore) -> str | None:
    """What stops ``store``'s alias being managed here, phrased to follow
    :attr:`QdrantStore.where`; ``None`` when nothing is in the way.

    A real collection named like the alias, or an alias naming anything but one of its
    generations: someone's own data, which ``rag-ingest`` must never switch away from or
    delete (S2-6's second review). The server would refuse the clash anyway, a collection
    named like an alias and an alias like a collection, but only once a run had embedded.
    """
    if store.collection in _collections(store):
        return "is a collection of its own, not the alias rag-ingest switches between generations"
    target = store.alias_target()
    if target is not None and not generation_pattern(store).fullmatch(target):
        return f"is an alias of {target!r}, which is not one of its generations"
    return None


class _Gone:
    """A generation that disappeared between two requests."""


_GONE: Final = _Gone()


def _metadata(store: QdrantStore, generation: str) -> dict[str, Any] | _Gone:
    """A generation's metadata: one ``GET /collections/{name}``, which returns all of it."""
    try:
        info = _call(store, lambda: store.client.get_collection(generation), generation=generation)
    except GenerationGoneError:
        return _GONE
    except ValueError:  # local mode's "Collection … not found"
        if generation not in _collections(store):
            return _GONE
        raise
    return dict(info.config.metadata or {})


def _complete(generation: str, metadata: Mapping[str, Any]) -> Manifest | str:
    """The generation's manifest when it is complete, else why it is not.

    Complete means marked so, after its count was checked, and with a manifest that names
    the generation itself: a copy restored under another name is not complete until its
    manifest is rewritten (DEC-25).
    """
    if metadata.get(COMPLETE_KEY) is not True:
        return "it is incomplete: the run that built it stopped before publishing it"
    try:
        manifest = parse_manifest(metadata.get(MANIFEST_KEY))
    except ManifestError as e:
        return f"its manifest cannot be used: {e}"
    if manifest.generation != generation:
        return f"its manifest describes {manifest.generation!r}, not this collection"
    return manifest


def live_index(store: QdrantStore) -> tuple[str, Manifest] | str:
    """The live generation and its manifest, or why there is none to use.

    The one rule for "a usable index" that ``rag-ingest`` (to update it) and the query side
    (to answer from it) share. It reads the alias and the target's metadata, and loads no
    model. Whether the embedder matches the config is the callers' to check.
    """
    blocked = in_the_way(store)
    if blocked is not None:
        return f"{store.where} {blocked}"
    for _ in range(2):
        target = store.alias_target()
        if target is None:
            return NO_INDEX
        metadata = _metadata(store, target)
        if isinstance(metadata, _Gone):
            # Switched and pruned between the two requests: look once more.
            continue
        found = _complete(target, metadata)
        if isinstance(found, str):
            return f"its live generation {target} cannot be used: {found}"
        return target, found
    return "the alias moved twice while it was read; try again"


def newest_complete(store: QdrantStore) -> str | None:
    """The newest complete generation, whatever the alias says: the one to point the alias
    back at when its live collection was deleted and took the alias with it (DEC-19)."""
    for name in reversed(_generations(store)):
        metadata = _metadata(store, name)
        if not isinstance(metadata, _Gone) and isinstance(_complete(name, metadata), Manifest):
            return name
    return None


# ---- writing a generation ------------------------------------------------------------------


@dataclass(frozen=True)
class OpenGeneration:
    """The live generation, as an update starts from it: its name and its point IDs."""

    name: str
    ids: frozenset[str]


def _scroll(store: QdrantStore, generation: str, *, everything: bool) -> Iterator[list[Any]]:
    """A generation's points, a page at a time, in point ID order."""
    offset = None
    while True:
        page, offset = _call(
            store,
            partial(
                store.client.scroll,
                generation,
                limit=BATCH,
                offset=offset,
                with_payload=everything,
                with_vectors=everything,
            ),
            generation=generation,
        )
        yield page
        if offset is None:
            return


def open_generation(store: QdrantStore, generation: str) -> OpenGeneration:
    """The point IDs ``generation`` holds, for an update to check against its manifest.

    Raises :class:`GenerationGoneError` when it has gone, and the store's other errors.
    """
    ids = frozenset(
        str(point.id) for page in _scroll(store, generation, everything=False) for point in page
    )
    return OpenGeneration(name=generation, ids=ids)


@dataclass(frozen=True)
class Embedded:
    """Chunks ready to add, as parallel lists: their IDs, texts, metadata and vectors, and
    their sparse vectors when the manifest has a sparse encoder (``None`` otherwise)."""

    ids: list[str]
    texts: list[str]
    metadatas: list[dict[str, Any]]
    vectors: list[list[float]]
    sparse: list[SparseVector] | None = None


@dataclass(frozen=True)
class Published:
    """What :func:`write_generation` published."""

    generation: str  # the new generation's collection, which its manifest names


def write_generation(
    store: QdrantStore,
    manifest: Manifest,
    *,
    base: OpenGeneration | None,
    delete: Sequence[str],
    add: Embedded,
) -> Published:
    """Build the next generation and publish it with one alias switch (the module docstring).

    With ``base`` (the live generation), its points are copied, all but ``delete``, then
    ``add`` is upserted: so a document whose loader changed gets its old chunk IDs back with
    new content. Without it, the generation holds ``add`` alone, which must not be empty
    (a full rebuild). The vectors' size is the manifest's embedder dimension. With a sparse
    record in the manifest, the generation has a sparse vector as well, with Qdrant's IDF,
    and ``add`` must carry one per chunk; without one, it must carry none. Copied points
    keep the vectors they have, so ``base`` must have the same vector configuration:
    ``rag-ingest`` rebuilds in full whenever the sparse record changes.

    Nothing is published until the last request, the switch. An exception before it
    leaves an incomplete generation for :func:`recover`, which the next run calls under
    the writer lock. A switch request that fails is read back: when the alias names the
    new generation, the server applied it and only its answer was lost, so the generation
    is published and returned. Pruning after the switch is the caller's job, through
    :func:`recover`.
    """
    if base is None and not add.ids:
        raise ValueError("a new index needs at least one chunk")
    hybrid = manifest.sparse is not None
    if hybrid != (add.sparse is not None):
        raise ValueError(
            "the chunks' sparse vectors must come with a sparse record in the manifest, and "
            "only with one"
        )
    live = store.alias_target()
    name = f"{store.collection}{SEPARATOR}{_next_stamp(store, live)}-{secrets.token_hex(4)}"
    written = manifest.model_copy(update={"generation": name})
    expected = sum(record.chunks for record in written.documents.values())
    client = store.client
    _create(store, name, written, hybrid=hybrid)
    _call(
        store,
        partial(
            client.create_payload_index,
            name,
            SOURCE_KEY,
            models.PayloadSchemaType.KEYWORD,
            wait=True,
        ),
    )
    if base is not None:
        dropped = set(delete)
        for page in _scroll(store, base.name, everything=True):
            kept = [
                models.PointStruct(id=point.id, vector=point.vector, payload=point.payload)
                for point in page
                if str(point.id) not in dropped
            ]
            if kept:
                _call(store, partial(client.upsert, name, points=kept, wait=True))
    sparse = add.sparse if add.sparse is not None else [None] * len(add.ids)
    for start in range(0, len(add.ids), BATCH):
        batch = slice(start, start + BATCH)
        points = [
            models.PointStruct(
                id=chunk,
                vector=_vectors(vector, lexical),
                payload={"page_content": text, "metadata": metadata},
            )
            for chunk, text, metadata, vector, lexical in zip(
                add.ids[batch],
                add.texts[batch],
                add.metadatas[batch],
                add.vectors[batch],
                sparse[batch],
                strict=True,
            )
        ]
        _call(store, partial(client.upsert, name, points=points, wait=True))
    count = _call(store, partial(client.count, name, exact=True)).count
    if count != expected:
        raise StoreError(
            f"the new generation {name} holds {count} chunks, but its manifest lists "
            f"{expected}; nothing was published"
        )
    _call(store, partial(client.update_collection, name, metadata={COMPLETE_KEY: True}))
    _publish(store, name)
    return Published(generation=name)


def _publish(store: QdrantStore, generation: str) -> None:
    """Switch the alias to ``generation``. A request that fails is read back: when the alias
    names the generation, the server applied it, and only its answer was lost. A read-back
    that fails too marks the error :attr:`StoreError.outcome_unknown`."""
    try:
        _switch(store, generation)
    except StoreError as e:
        switched = _switched_to(store, generation)
        if not switched:
            e.outcome_unknown = switched is None
            raise


def _create(store: QdrantStore, name: str, manifest: Manifest, *, hybrid: bool) -> None:
    """Create the generation ``name``: its dense vector by cosine, its sparse one with
    Qdrant's IDF when ``hybrid``, and its manifest in its metadata, beside ``complete: false``.

    A retry after a lost answer finds the collection listed, and counts as done: the name is
    ours alone (a fresh stamp and 8 random hex digits), so what is listed is what the lost
    request created. Repeated blindly, it would answer 409 (checked on Qdrant 1.19.2).
    """
    tries = itertools.count(1)

    def create() -> None:
        if next(tries) > 1 and name in {c.name for c in store.client.get_collections().collections}:
            return
        store.client.create_collection(
            name,
            vectors_config={
                VECTOR: models.VectorParams(
                    size=manifest.embedder.dimension, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config=(
                {SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)}
                if hybrid
                else None
            ),
            metadata={MANIFEST_KEY: manifest_payload(manifest), COMPLETE_KEY: False},
        )

    _call(store, create)


def _sparse(vector: SparseVector) -> models.SparseVector:
    """Our sparse vector as Qdrant's."""
    return models.SparseVector(indices=list(vector.indices), values=list(vector.values))


def _vectors(dense: list[float], sparse: SparseVector | None) -> dict[str, Any]:
    """A new point's named vectors: the dense one, and the sparse one when there is one."""
    if sparse is None:
        return {VECTOR: dense}
    return {VECTOR: dense, SPARSE: _sparse(sparse)}


def _switched_to(store: QdrantStore, generation: str) -> bool | None:
    """Whether the alias names ``generation``, read back after its switch request failed;
    ``None`` when it could not be read.

    The server may have applied the switch and lost only the answer (a read timeout, a
    reset connection). Then the run published, and must say so rather than "published
    nothing" with exit 2 (S3-2's second review). A read that fails too leaves the
    failure as it was: the next run's :func:`recover` keeps whichever generation is live.

    Retried, but never refused by the breaker: the switch's own failed attempts may just have
    opened it, and this one read decides what the run reports (S3-6).
    """
    try:
        with _translated(store):
            found = resilience.retrying(resilience.QDRANT_ATTEMPTS, _transient)(
                store.client.get_aliases
            )
    except StoreError:
        return None
    return any(
        a.alias_name == store.collection and a.collection_name == generation for a in found.aliases
    )


def _switch(store: QdrantStore, generation: str) -> None:
    """Point the alias at ``generation``: delete and create in one request, which Qdrant
    applies atomically. The delete is sent on the first publish too, with no alias to
    delete; the server accepts that, and a repeat of the whole request (checked on 1.19.2)."""
    operations: list[models.DeleteAliasOperation | models.CreateAliasOperation] = [
        models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=store.collection)),
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=generation, alias_name=store.collection)
        ),
    ]
    _call(
        store, partial(store.client.update_collection_aliases, change_aliases_operations=operations)
    )


def _usable(store: QdrantStore, generation: str) -> bool:
    """Whether ``generation`` is there, complete, and holds the chunks its manifest lists.

    The count is checked too because an upload onto the alias replaces a generation's points
    and keeps its metadata, so it still reads as complete (checked on 1.19.2).
    """
    metadata = _metadata(store, generation)
    if isinstance(metadata, _Gone):
        return False
    manifest = _complete(generation, metadata)
    if not isinstance(manifest, Manifest):
        return False
    listed = sum(record.chunks for record in manifest.documents.values())
    count = partial(store.client.count, generation, exact=True)
    return _call(store, count, generation=generation).count == listed


def recover(store: QdrantStore) -> list[str]:
    """Delete what earlier runs left among ``store``'s generations; return the names deleted.

    - **The alias names a generation:** keep it and the newest complete generation older than
      it, the previous one, which a reader may still be searching (with none complete, the
      newest older one). Every other goes, newer ones included: a generation newer than the
      live one is a run that stopped before its switch, so it is incomplete by definition.
    - **The alias names anything else:** nothing here can be told live; touch nothing.
    - **No alias:** delete only the generations that cannot be used (:func:`_usable`): the
      incomplete ones, and a complete one whose point count is not its manifest's. Qdrant
      deletes an alias with its target, so a lost live collection leaves no alias, and the
      previous generation, by then the last usable copy, must survive it (design review 2).

    A generation's snapshots go before it: once it has gone, the server can neither list nor
    delete them (DEC-25). Call it under the writer lock: at the start of a run, and after a
    switch to prune.
    """
    generations = _generations(store)
    target = store.alias_target()
    if target is not None:
        if target not in generations:
            return []
        older = [name for name in generations if name < target]
        keep = {target, *older[-1:]}
        if len(older) > 1:
            # Not by name alone: a generation overwritten or half-written since it was
            # published must not cost the good one before it its place.
            usable = (name for name in reversed(older) if _usable(store, name))
            keep = {target, next(usable, older[-1])}
    else:
        keep = {name for name in generations if _usable(store, name)}
    deleted = []
    for name in generations:
        if name not in keep:
            try:
                _delete_snapshots(store, name)
            except StoreUnavailableError:
                raise
            except StoreError as e:
                # A file left on the server is no reason to keep the generation, or to stop.
                logger.warning("Could not delete the snapshots of %s: %s", name, e)
            # One already gone answers False, and counts as deleted: so does a repeat.
            _call(store, partial(store.client.delete_collection, name))
            deleted.append(name)
    return deleted


# ---- snapshots (DEC-25, S3-10) --------------------------------------------------------------


def server_version(store: QdrantStore) -> str:
    """The server's version, such as ``1.19.2``."""
    return str(_call(store, store.client.info).version)


def version_problem(taken: str, server: str) -> str | None:
    """Why a snapshot taken on Qdrant ``taken`` does not suit one at ``server``, or ``None``.

    Qdrant supports the same minor version, at the same patch or a later one, and the next
    minor (its documentation, "Snapshots", read 2026-12-29).
    """
    was, now = (tuple(map(int, re.findall(r"\d+", v)[:3])) for v in (taken, server))
    known = len(was) == len(now) == 3 and was[0] == now[0]
    if known and ((was[1] == now[1] and was[2] <= now[2]) or was[1] + 1 == now[1]):
        return None
    return (
        f"it was taken on Qdrant {taken}, and this server is {server}. Qdrant restores a "
        f"snapshot on the same minor version, at the same patch or a later one, or on the next "
        f"minor version"
    )


@contextmanager
def _snapshot_client(store: QdrantStore) -> Iterator[QdrantClient]:
    """A client for one snapshot or upload, with :data:`SNAPSHOT_TIMEOUT_S`."""
    client = connect(store.url, StoreSettings().api_key, SNAPSHOT_TIMEOUT_S)
    try:
        yield client
    finally:
        client.close()


def _aside[T](store: QdrantStore, request: Callable[[], T], *, generation: str) -> T:
    """``request``, about a generation's snapshot files: retried as :func:`_call` retries, but
    outside the breaker. A folder the server cannot read answers 500, and three of those would
    open the breaker and refuse the deletion of the generation itself (S3-10's first review).
    """
    with _translated(store, generation):
        return resilience.retrying(resilience.QDRANT_ATTEMPTS, _transient)(request)


def _snapshot_names(store: QdrantStore, generation: str) -> set[str]:
    """The snapshots the server holds of ``generation``; none when it has gone."""
    try:
        found = _aside(
            store, partial(store.client.list_snapshots, generation), generation=generation
        )
    except GenerationGoneError:
        return set()
    return {snapshot.name for snapshot in found}


def _delete_snapshots(
    store: QdrantStore, generation: str, *, keep: Iterable[str] = frozenset()
) -> None:
    """Delete the server's snapshots of ``generation``, all but ``keep``. One that has gone
    already counts as deleted, as a repeat after a lost answer finds."""
    for name in sorted(_snapshot_names(store, generation).difference(keep)):
        try:
            _aside(
                store,
                partial(store.client.delete_snapshot, generation, name, wait=True),
                generation=generation,
            )
        except GenerationGoneError:
            continue


def snapshot(store: QdrantStore, generation: str, dest: Path) -> str:
    """Write a snapshot of ``generation`` to ``dest``, a new file only its owner reads, and
    return its sha256, which is the server's own for it.

    Call it under the writer lock, so that no recovery deletes the generation meanwhile. The
    server's copy is deleted however this ends; should that fail, a warning says so, and
    :func:`recover` deletes it with its generation. A snapshot someone else took stays.
    Raises the store's errors, and ``OSError`` for ``dest``, which is then left incomplete.
    """
    theirs = _snapshot_names(store, generation)
    if theirs:
        logger.warning(
            "Qdrant already holds %d snapshot(s) of %s, which stay: %s. A run that was killed "
            "leaves one; if they are not yours, delete them in Qdrant",
            len(theirs),
            generation,
            ", ".join(sorted(theirs)),
        )
    with _snapshot_client(store) as client:
        try:
            with _translated(store, generation, retried=False):
                made = client.create_snapshot(generation, wait=True)
            if made is None or made.checksum is None:
                raise StoreError(f"Qdrant at {store.url} gave no checksum for its snapshot")
            with _translated(store, generation, retried=False):
                sha256 = _download(client, generation, made.name, dest)
        finally:
            try:
                _delete_snapshots(store, generation, keep=theirs)
            except StoreError as e:
                logger.warning("Could not delete the server's copy of the snapshot: %s", e)
    if sha256 != made.checksum:
        raise StoreError(
            f"the snapshot of {generation} arrived damaged: its sha256 is {sha256}, not the "
            f"server's {made.checksum}"
        )
    return sha256


def _download(client: QdrantClient, generation: str, name: str, dest: Path) -> str:
    """Stream the snapshot ``name`` to ``dest``, fsynced; return its sha256.

    Through the REST client's own httpx client, which carries the key: qdrant-client 1.19.1's
    ``get_snapshot`` reads the answer as JSON, and fails on it (checked).
    """
    digest = hashlib.sha256()
    api = client.http.client
    url = f"{api.host.rstrip('/')}/collections/{generation}/snapshots/{name}"
    descriptor = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as out:
        try:
            with api._client.stream("GET", url) as answer:
                if answer.status_code != 200:
                    answer.read()
                    raise UnexpectedResponse.for_response(answer)
                for piece in answer.iter_bytes(1 << 20):
                    digest.update(piece)
                    out.write(piece)
        except HTTPError as e:
            raise ResponseHandlingException(e) from e
        out.flush()
        os.fsync(out.fileno())
    return digest.hexdigest()


def _drop_upload(store: QdrantStore, name: str) -> None:
    """Delete the file a failed upload left in the server's ``snapshots/<name>/``.

    Qdrant moves an upload there before it recovers it, and keeps it when the recovery fails;
    with no collection ``name``, it can neither list nor delete it (checked on 1.19.2). So an
    empty collection of that name is made, emptied of its snapshots and dropped. Where
    ``name`` exists already, :func:`recover` deletes both. A failure only warns.
    """
    try:
        if name in _collections(store):
            return
        vectors = models.VectorParams(size=1, distance=models.Distance.COSINE)
        _call(store, partial(store.client.create_collection, name, vectors_config=vectors))
        _delete_snapshots(store, name)
        _call(store, partial(store.client.delete_collection, name))
    except StoreError as e:
        logger.warning(
            "The upload may have left a copy of the snapshot on Qdrant's volume, in "
            "snapshots/%s/, which could not be deleted: %s",
            name,
            e,
        )


def restore(store: QdrantStore, path: Path, manifest: Manifest, *, sha256: str) -> Published:
    """Upload the snapshot at ``path`` as a new generation, and publish it with one alias switch.

    ``manifest`` is the snapshotted generation's, and ``sha256`` the file's, which the server
    checks as well. The caller has refused what must be refused: a file whose sha256 differs, a
    config that cannot use the manifest, a server the snapshot does not suit
    (:func:`version_problem`) and an alias that is not ours (:func:`in_the_way`). It holds the
    writer lock, and has run :func:`recover`, so that the live generation is the newest and
    becomes the previous one.

    Nothing is published until the switch. An exception before it leaves a generation whose
    manifest names another, so it is not complete, and :func:`recover` deletes it.
    """
    newest = max(_generations(store), default=None)
    name = f"{store.collection}{SEPARATOR}{_next_stamp(store, newest)}-{secrets.token_hex(4)}"
    aliases = _call(store, store.client.get_aliases).aliases
    if name in _collections(store) or name in {alias.alias_name for alias in aliases}:
        # An upload would replace that collection's data in place, through an alias too.
        raise StoreError(f"{name} exists already at {store.url}; nothing was uploaded")
    try:
        with (
            _snapshot_client(store) as client,
            open(path, "rb") as file,
            _translated(store, retried=False),
        ):
            client.http.snapshots_api.recover_from_uploaded_snapshot(
                collection_name=name,
                wait=True,
                priority=models.SnapshotPriority.SNAPSHOT,
                checksum=sha256,
                snapshot=file,
            )
    except StoreUnavailableError:
        raise  # no answer: the server may still be working on the upload
    except StoreError:
        _drop_upload(store, name)
        raise
    try:
        _delete_snapshots(store, name)  # the copy the upload left
    except StoreError as e:
        # The upload succeeded: publish it. recover() deletes the copy with its generation.
        logger.warning("Could not delete the server's copy of the snapshot: %s", e)
    metadata = _metadata(store, name)
    if isinstance(metadata, _Gone):
        raise StoreError(f"the restored generation {name} disappeared")
    held = metadata.get(MANIFEST_KEY)
    if held is not None and held != manifest_payload(manifest):
        raise StoreError(
            f"the snapshot {path.name} holds another generation than its manifest describes"
        )
    expected = sum(record.chunks for record in manifest.documents.values())
    count = _call(store, partial(store.client.count, name, exact=True)).count
    if count != expected:
        raise StoreError(
            f"the restored generation {name} holds {count} chunks, but its manifest lists "
            f"{expected}"
        )
    renamed = manifest_payload(manifest.model_copy(update={"generation": name}))
    written = {MANIFEST_KEY: renamed, COMPLETE_KEY: True}
    _call(store, partial(store.client.update_collection, name, metadata=written))
    _publish(store, name)
    return Published(generation=name)


# ---- reading -------------------------------------------------------------------------------


def source_filter(sources: Sequence[str]) -> models.Filter | None:
    """The filter that keeps the chunks of ``sources``, corpus-relative paths, or ``None``
    for no filter when there are none."""
    if not sources:
        return None
    return models.Filter(
        must=[models.FieldCondition(key=SOURCE_KEY, match=models.MatchAny(any=list(sources)))]
    )


def search(
    store: QdrantStore,
    generation: str,
    query: list[float] | SparseVector,
    k: int,
    *,
    sources: Sequence[str] = (),
) -> list[Any]:
    """The ``k`` points that score highest for ``query`` in ``generation``, by exact search,
    cut by our own rule: score, then point ID (the module docstring).

    ``query`` is an embedding, searched against the dense vectors by cosine, or a
    :class:`~rag_qa.sparse.SparseVector`, against the sparse ones, which Qdrant scores with
    its IDF; a sparse search finds only points that share a term with it. With ``sources``,
    only those documents' chunks are searched (:func:`source_filter`).

    The request asks for :data:`CUT_MARGIN` more than ``k``, and doubles its limit while
    the last point it got ties the point at the cut: then more tied points may lie beyond
    the limit, and the server would have chosen among them by layout. Once the last point
    scores below the cut, every point tied with the cut is in hand.
    """
    using, sent = (SPARSE, _sparse(query)) if isinstance(query, SparseVector) else (VECTOR, query)
    limit = k + CUT_MARGIN
    while True:
        try:
            points = _query(store, generation, sent, using, sources, limit)
        except ValueError as e:  # local mode's "Collection … not found"
            if generation not in _collections(store):
                raise GenerationGoneError(f"the index generation {generation} is gone") from e
            raise
        if len(points) < limit or points[-1].score < points[k - 1].score:
            break
        limit *= 2
    return sorted(points, key=lambda point: (-point.score, str(point.id)))[:k]


def _query(
    store: QdrantStore,
    generation: str,
    sent: list[float] | models.SparseVector,
    using: str,
    sources: Sequence[str],
    limit: int,
) -> list[Any]:
    """One exact search request, retried as every request is (:func:`_call`). Its timeout is
    worked out at each attempt, so a retry inside a retrieval gets only what is left of the
    deadline (:func:`_request_timeout`)."""
    return _call(
        store,
        lambda: store.client.query_points(
            generation,
            query=sent,
            using=using,
            query_filter=source_filter(sources),
            limit=limit,
            with_payload=True,
            search_params=models.SearchParams(exact=True),
            timeout=_request_timeout(store),
        ),
        generation=generation,
    ).points


def fuse(
    ranked: Sequence[Sequence[Any]],
    *,
    rrf_k: int,
    limit: int,
    weights: Sequence[float] | None = None,
) -> list[Any]:
    """Reciprocal rank fusion of ``ranked`` lists of points, each best first (DEC-20).

    A point scores ``weight / (rrf_k + rank)``, summed over the lists it is in, with
    one-based ranks; every list weighs 1 unless ``weights`` says otherwise. The fused
    points are ordered by that score, ties by point ID, and cut to ``limit``. Ties are the
    rule, not the exception: a point at rank r of one list scores the same whichever list
    that is. Each point keeps its payload from the first list that holds it; its ``score``
    is left as that list's, since the fused score is ours alone.
    """
    if weights is None:
        weights = [1.0] * len(ranked)
    if len(weights) != len(ranked):
        raise ValueError(f"{len(ranked)} lists to fuse, but {len(weights)} weights")
    scores: dict[str, float] = {}
    points: dict[str, Any] = {}
    for weight, found in zip(weights, ranked, strict=True):
        for rank, point in enumerate(found, 1):
            key = str(point.id)
            scores[key] = scores.get(key, 0.0) + weight / (rrf_k + rank)
            points.setdefault(key, point)
    order = sorted(scores, key=lambda key: (-scores[key], key))
    return [points[key] for key in order[:limit]]


class QdrantRetriever(BaseRetriever):
    """Retrieval from one generation: dense, as FAISS's retriever returned it, or hybrid.

    The same ``page_content``, metadata and ``id`` for each chunk, and nothing else: no
    score or collection keys in the metadata, which the prompt and the sources read.
    Synchronous only, so awaiting it runs this same code in an executor, as every answer
    and tier 1 do (``ainvoke``).

    **Hybrid** (``sparse`` set): the dense and sparse searches each keep ``prefetch``
    points, and :func:`fuse` merges them with ``rrf_k``, down to ``k``. A question with no
    tokens, all stopwords, has no sparse search, and the dense list is fused alone.

    **Sources:** ``invoke(question, sources=[...])`` limits every search to those corpus
    documents. LangChain hands a retriever's extra keyword arguments to
    :meth:`_get_relevant_documents` once its signature names them.

    **Spans** while tracing is on (S3-7b): ``rag.embed_query``, then ``rag.vector_search``,
    which holds every request a search makes to Qdrant (both branches and their fusion when
    hybrid), with the generation it searched and the mode.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: QdrantStore
    generation: str
    embeddings: Embeddings
    k: int
    sparse: Bm25Encoder | None = None
    prefetch: int | None = None
    rrf_k: int | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        sources: Sequence[str] = (),
    ) -> list[Document]:
        with tracing.span(tracing.EMBED_QUERY):
            vector = self.embeddings.embed_query(query)
        dense = self.sparse is None or self.prefetch is None or self.rrf_k is None
        searched = {
            DB_SYSTEM_NAME: tracing.QDRANT,
            DB_COLLECTION_NAME: self.generation,
            tracing.MODE: "dense" if dense else "hybrid",
        }
        with tracing.span(tracing.VECTOR_SEARCH, searched, kind=SpanKind.CLIENT):
            if self.sparse is None or self.prefetch is None or self.rrf_k is None:
                found = search(self.store, self.generation, vector, self.k, sources=sources)
            else:
                lists = [
                    search(self.store, self.generation, vector, self.prefetch, sources=sources)
                ]
                lexical = self.sparse.encode_query(query)
                if lexical.indices:
                    lists.append(
                        search(self.store, self.generation, lexical, self.prefetch, sources=sources)
                    )
                found = fuse(lists, rrf_k=self.rrf_k, limit=self.k)
        docs = []
        for point in found:
            payload = point.payload or {}
            docs.append(
                Document(
                    id=str(point.id),
                    page_content=payload["page_content"],
                    metadata=payload["metadata"],
                )
            )
        return docs


def retriever(
    store: QdrantStore,
    generation: str,
    embeddings: Embeddings,
    spec: Mapping[str, Any],
    *,
    sparse: Bm25Encoder | None = None,
    k: int,
) -> BaseRetriever:
    """A retriever over ``generation``, bound to it, returning ``k`` chunks.

    ``spec`` is the config's retriever settings (``RetrieverSpec.kwargs()``); the schema
    has refused any search but similarity already. ``k`` is the caller's: the spec's own,
    or the reranker's candidates (DEC-16). A hybrid spec needs ``sparse``, the encoder that
    wrote the generation's sparse vectors, which encodes the queries too.
    """
    search_type = spec.get("search_type")
    if search_type is not None and search_type not in SEARCH_TYPES:
        raise ValueError(f"search_type {search_type!r} is not supported by the store")
    if spec.get("mode", "dense") != "hybrid":
        return QdrantRetriever(store=store, generation=generation, embeddings=embeddings, k=k)
    if sparse is None:
        raise ValueError("a hybrid retriever needs the sparse encoder that wrote the index")
    return QdrantRetriever(
        store=store,
        generation=generation,
        embeddings=embeddings,
        k=k,
        sparse=sparse,
        prefetch=spec["prefetch"],
        rrf_k=spec["rrf_k"],
    )
