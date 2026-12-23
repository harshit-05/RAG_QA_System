"""Corpus ingestion: walk, compare with the manifest, embed what changed, publish.

Depends on components, config, manifest and the vector store only. It must never import
:mod:`rag_qa.chain` (ARCHITECTURE.md §0.2) — in v2 the dependency ran the wrong way,
which made ingestion drag the whole query stack in with it.

:func:`ingest` returns an :class:`IngestReport` instead of only logging, so the Phase 2
``/v1/ingest`` job (S2-7) can report the same numbers the CLI does.

**Incremental (DEC-17, S2-6).** A run compares the corpus walk with the live generation's
manifest, and sorts each document into added, changed (its bytes, its loader's identity or
its splitter's differ), removed or unchanged. Only added and changed documents are loaded,
split and embedded: the *prepare* phase. The *apply* phase then builds a new generation in
Qdrant from the live one's points, without the chunks of removed and changed documents,
plus the new ones, and publishes it with one atomic alias switch
(:mod:`rag_qa.vectorstore`, DEC-19). The live generation is never written to, so a crash
or an exception publishes nothing.

A run rebuilds the index in full, and logs why, when there is no index or no usable
manifest, when the embedder's identity changed, when this code makes chunks differently
(:data:`rag_qa.manifest.CHUNKING_VERSION`), when the sparse encoder appeared, went or
changed (S3-5), when the manifest disagrees with its generation, or with ``--rebuild``. A
changed splitter rebuilds nothing in full: it changes the documents it chunks, which are
re-embedded (S3-4).

**Sparse vectors** (DEC-20, S3-5). With ``pipeline.ingestion.sparse_encoder`` set, every
chunk embedded also gets its BM25 vector (:mod:`rag_qa.sparse`), and the generation holds
both; an update copies the unchanged chunks' sparse vectors with their dense ones.

**What the walk leaves out** (:func:`scan_corpus`): hidden and lock files, symlinks, a file
whose extension has no loader, and, since S3-4, a file above ``max_file_mb``. Each is
reported, and none is indexed, so a file indexed earlier is removed as a deleted one is.
Tier 2's ``corpus`` fingerprint uses the same walk.

**One writer per state folder.** A run holds an advisory ``flock(2)`` on ``ingest.lock`` in
``paths.state`` from start to finish. A second run with the same folder, from the CLI or
the API, exits 2: "another ingestion is running". The lock is a file and the index is a
Qdrant collection, so every writer of one alias must share the folder; a second checkout
on the same host does not (STATUS.md caveat 36). Sharing it, they share one uid too: a
folder or lock file another user created exits 2 as well, naming the file (S3-9, caveat 33).

**Error policy (S1-4, ISS-05, NFR-7).** Two kinds of failure, handled differently:

* a *configuration* problem — an invalid config, a missing or unreadable corpus
  directory, a loader that cannot be built — is the same for every file, so the run
  stops at once with the problem named;
* a *document* problem — one corrupt, unreadable or mis-encoded file, or a folder that
  cannot be listed — is recorded and the run continues with the rest (NFR-7). In an
  update the document keeps its previous chunks and manifest entry (DEC-17, which
  supersedes DEC-13 there); a full rebuild leaves it out. Either way the run fails at the
  end, and the next run tries the document again.

Failures and log lines carry no absolute path: S2-7 returns both over HTTP (DEC-18).

**What a run says** (NFR-3, NFR-10, S3-7). The progress is the log, on stderr, through
:func:`rag_qa.observability.logs.configure_logging`: in a terminal the same lines as before,
and JSON lines when read by a machine. The summary and the outcome are printed on stdout. A
run times its phases, and the summary reports its throughput: pages loaded, chunks embedded
and points written per second; the "Published …" line carries the same as fields.

**Its trace** (NFR-10, S3-7b). While tracing is on, a run is a ``rag.ingest`` span, with its
counts as attributes, and with a child for each step: the corpus walk, the loading and
splitting (``load_s``), the embedding (``embed_s``) and the publishing (``write_s``). The API's
jobs run it too, in their request's trace; ``rag-ingest`` turns tracing on with
``OTEL_EXPORTER_OTLP_ENDPOINT`` (:mod:`rag_qa.observability.tracing`).

``rag-ingest`` exit codes: **0** the index matches the corpus; **1** the run completed but
a document or folder could not be read, or there was nothing to index — and also an
unexpected error, which exits 1 with a traceback (Python's own status for an unhandled
exception), so 1 alone does not say whether an index was published; **2** the run could
not start (configuration problem, a trace endpoint that is not an http(s) URL, another
ingestion running, something in the alias's way, or a command-line usage error, as
``argparse`` uses), or Qdrant could not be used, before the run or during it, which
publishes nothing.
"""

import argparse
import fcntl
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from opentelemetry.semconv.attributes.db_attributes import DB_COLLECTION_NAME, DB_SYSTEM_NAME
from opentelemetry.trace import Span

from rag_qa.components import (
    build_embedder,
    build_loader,
    build_sparse_encoder,
    build_splitter,
    build_store,
    configured_sparse,
)
from rag_qa.config import ConfigError, load_config
from rag_qa.manifest import (
    CHUNKING_VERSION,
    STORE,
    DocumentRecord,
    EmbedderRecord,
    FileState,
    Manifest,
    SparseRecord,
    SplitterRecord,
    chunk_id,
    diff,
    embedder_identity,
    file_sha256,
    same_sparse,
    spec_identity,
)
from rag_qa.observability import logs, tracing
from rag_qa.schema import RagConfig
from rag_qa.settings import ENV_CONFIG
from rag_qa.vectorstore import (
    Embedded,
    OpenGeneration,
    QdrantStore,
    StoreError,
    StoreUnavailableError,
    in_the_way,
    live_index,
    open_generation,
    recover,
    write_generation,
)

#: The writer lock's file, in ``paths.state``.
LOCK_FILE = "ingest.lock"

EXIT_OK = 0
EXIT_RUN_FAILED = 1
EXIT_CANNOT_START = 2

#: Progress and document failures. ``rag-ingest`` writes it to stderr, through structlog
#: (S3-7); the API's job (S2-7) keeps the same records' messages in its log.
logger = logging.getLogger(__name__)

#: The text an update embeds first, to check the embedder still makes vectors of the size
#: the index holds.
DIMENSION_PROBE = "dimension check"

#: The bytes in one of ``max_file_mb``'s MB: decimal, so the corpus's largest file,
#: 25,370,930 bytes, is the 25.4 MB the config's comment names.
MEGABYTE = 1_000_000


@dataclass
class IngestReport:
    """What one ingestion run did.

    ``documents`` and ``chunks`` count the pages loaded and the chunks embedded by this
    run, so an update that changed nothing reports 0 of each. ``found`` counts the corpus
    files a loader is mapped to and ``max_file_mb`` admits. ``added`` … ``unchanged`` sort
    those files against the manifest, and ``kept`` counts failed documents that kept their
    previous chunks. ``rebuild`` says why the run rebuilt the index in full, or set out to
    (``None`` for an update), and ``published`` names the generation it published (``None``
    when it published nothing: then the previous index, if any, is still the live one).

    ``skipped`` and ``symlinks`` hold corpus-relative names, and ``failed`` holds
    ``(name, "Type: message")`` pairs with no absolute path in them: documents, and
    folders that could not be listed (named with a trailing slash). ``too_large`` holds
    ``(name, size in bytes)`` for each file above ``max_file_mb``, the limit the run
    applied (``None``: no limit). ``ignored`` counts hidden and lock files, and hidden
    folders once each: the walk never enters them, and a ``.git`` folder alone can hold
    thousands of files.

    The seconds are this run's phases (NFR-3, S3-7): ``load_s`` loading and splitting the
    documents, ``embed_s`` making their vectors, dense and sparse, and ``write_s`` writing
    the new generation and switching to it; ``points`` counts the points it holds, copied
    and new.
    """

    documents: int = 0
    chunks: int = 0
    found: int = 0
    added: int = 0
    changed: int = 0
    removed: int = 0
    unchanged: int = 0
    kept: int = 0
    rebuild: str | None = None
    published: str | None = None
    skipped: list[str] = field(default_factory=list)
    too_large: list[tuple[str, int]] = field(default_factory=list)
    max_file_mb: float | None = None
    symlinks: list[str] = field(default_factory=list)
    ignored: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    load_s: float = 0.0
    embed_s: float = 0.0
    write_s: float = 0.0
    points: int = 0

    def rates(self) -> dict[str, float]:
        """NFR-3's throughput, per second, for each phase that ran: pages loaded, chunks
        embedded, points written."""
        rates = {}
        for name, count, seconds in (
            ("pages_per_s", self.documents, self.load_s),
            ("chunks_per_s", self.chunks, self.embed_s),
            ("points_per_s", self.points, self.write_s),
        ):
            if count and seconds > 0:
                rates[name] = count / seconds
        return rates

    def summary(self) -> str:
        """The run in a few lines. A line, or a part of one, whose count is zero is left
        out (S2-8): every run used to print "Skipped 0 symlink(s)" and its kind."""
        lines = []
        if self.documents:
            pages = _counted(self.documents, "document page/section", "document pages/sections")
            lines.append(f"Loaded {pages}, split into {_counted(self.chunks, 'chunk', 'chunks')}.")
        if self.rebuild is not None and self.published is not None:
            lines.append(f"Rebuilt the index in full: {self.rebuild}.")
        elif self.rebuild is not None:
            lines.append(f"A full rebuild was due ({self.rebuild}), but published nothing.")
        documents = "; ".join(
            part
            for part in (
                _nonzero(
                    (self.added, "added"),
                    (self.changed, "changed"),
                    (self.removed, "removed"),
                    (self.unchanged, "unchanged"),
                ),
                _nonzero((self.kept, "failed and kept their previous chunks")),
            )
            if part
        )
        if documents:
            lines.append(f"Documents: {documents}.")
        rates = self.rates()
        if rates:
            parts = [
                f"{_shown_rate(rates[name])} {what}"
                for name, what in (
                    ("pages_per_s", "pages/s loaded"),
                    ("chunks_per_s", "chunks/s embedded"),
                    ("points_per_s", "points/s written"),
                )
                if name in rates
            ]
            lines.append(f"Throughput: {', '.join(parts)}.")
        if self.skipped:
            lines.append(f"Skipped {len(self.skipped)} file(s) with no configured loader.")
        if self.too_large:
            above = f"above {_limit(self.max_file_mb)} (max_file_mb)"
            lines.append(f"Skipped {len(self.too_large)} file(s) {above}.")
        if self.symlinks:
            lines.append(f"Skipped {len(self.symlinks)} symlink(s) (not followed).")
        if self.ignored:
            lines.append(f"Ignored {self.ignored} hidden or lock file(s) and folder(s).")
        if self.failed:  # "item(s)": a folder that could not be listed counts as one
            lines.append(f"Failed {len(self.failed)} item(s).")
        lines += [f"  - {name}: {error}" for name, error in self.failed]
        return "\n".join(lines)


def _counted(count: int, one: str, many: str) -> str:
    """``count`` and the noun that agrees with it: "1 chunk", "0 chunks", "7 chunks"."""
    return f"{count} {one if count == 1 else many}"


def _shown_rate(rate: float) -> str:
    """A rate to three significant figures, never as an exponent: ``0.523``, ``9.84``,
    ``57.2``, ``1,438``."""
    if rate >= 100:
        return f"{rate:,.0f}"
    return f"{rate:.{2 if rate < 10 else 1}f}" if rate >= 1 else f"{rate:.3f}"


def _nonzero(*counts: tuple[int, str]) -> str:
    """``"1 added, 3 unchanged"``: each count that is not zero, in order; "" if none is."""
    return ", ".join(f"{count} {what}" for count, what in counts if count)


def _exact_mb(max_file_mb: float) -> Decimal:
    """``max_file_mb`` exactly as written. As floats, 0.000249 MB is 248.99999999999997
    bytes, which would turn away the 249-byte file the limit admits."""
    return Decimal(repr(max_file_mb))


def _megabytes(size: int, limit: Decimal) -> str:
    """A file's size in MB above ``limit``: to three significant figures, or as many more
    digits as it takes to read as above it, and never as an exponent. ``25.4``, ``1.52``,
    ``0.005``, ``1,250``; and ``12.35``, not ``12.3``, above a 12.345 MB limit."""
    exact = Decimal(size) / MEGABYTE  # exact: six decimal places at most
    places = min(6, max(0, 2 - exact.adjusted()))
    shown = exact.quantize(Decimal(1).scaleb(-places))
    while shown <= limit and places < 6:
        places += 1
        shown = exact.quantize(Decimal(1).scaleb(-places))
    return f"{shown.normalize():,f}"


def _limit(max_file_mb: float | None) -> str:
    """``max_file_mb`` for a line, as written: ``the 50 MB limit``, ``the 0.00001 MB limit``."""
    if max_file_mb is None:
        return "the limit"
    return f"the {_exact_mb(max_file_mb).normalize():,f} MB limit"


def _ignored(relative: Path) -> bool:
    """Hidden files and folders, and Office lock files: never corpus documents.

    Recursion reaches folders the flat listing never did. A hidden folder such as
    ``.ipynb_checkpoints`` holds copies that would be indexed twice and crowd the
    top-k; ``.git`` holds nothing to index. Word's ``~$report.docx`` lock file ends
    in ``.docx`` but is not one, so it would count as a failed file while the
    document is open. LibreOffice's ``.~lock.*#`` is covered by the hidden rule.
    """
    return any(part.startswith(".") for part in relative.parts) or relative.name.startswith("~$")


class CorpusUnreadableError(Exception):
    """The corpus directory is there but cannot be listed. Like a missing one, that is the
    setup's problem, not one document's, so the run cannot start (exit 2)."""


def _check_corpus(data_path: Path) -> None:
    try:
        found = data_path.is_dir()
        if found:
            with os.scandir(data_path):  # what the walk opens first
                pass
    except OSError as e:
        # Otherwise the walk reports the root as an unreadable folder, "./", and the run
        # exits 1 as if one document were bad (S2-8).
        raise CorpusUnreadableError(
            f"Corpus directory not readable: {data_path} ({e.strerror}; set by paths.data "
            f"or RAG_DATA_PATH)"
        ) from None
    if not found:
        # A walk of a missing directory yields nothing rather than raising, which
        # would read as "0 documents" instead of naming the real problem.
        raise FileNotFoundError(
            f"Corpus directory not found: {data_path} (set by paths.data or RAG_DATA_PATH)"
        )


@dataclass
class CorpusListing:
    """What the corpus walk found: files to load, symlinks passed over, ignored count,
    and folders it could not list, each with the error."""

    files: list[Path]
    symlinks: list[Path]
    ignored: int
    unreadable: list[tuple[Path, str]] = field(default_factory=list)


def discover_files(data_path: Path) -> CorpusListing:
    """Walk the corpus directory, subdirectories included (ISS-13).

    * Hidden paths and Office lock files are **ignored** (:func:`_ignored`) and only
      counted: they were never documents. An ignored folder is pruned from the walk
      and counted once; nothing inside it is read.
    * Symlinks — to files, to folders, or broken — are **never followed** and are
      listed. One rule, where before a linked file was read even from outside the
      corpus while a linked folder was not walked (Python 3.12's ``rglob`` does
      not descend into one). The corpus is the directory's real contents.
    * A folder that cannot be listed is **unreadable** and returned with its error:
      what is inside it cannot be read this time, so the run must fail (NFR-7).
      ``rglob`` would pass over it without a word.
    * Everything else that is a file is returned, sorted by full path: for a flat
      corpus that is the old ``sorted(os.listdir())`` order, so chunk order, and
      with it the index, is unchanged for existing corpora.
    """
    _check_corpus(data_path)
    files, symlinks, ignored, unreadable = [], [], 0, []

    def could_not_list(error: OSError) -> None:
        unreadable.append((Path(error.filename), f"{type(error).__name__}: {error.strerror}"))

    # follow_symlinks=False: a linked folder arrives in `names`, not `folders`, so it
    # is listed as a symlink below instead of walked.
    for folder, folders, names in data_path.walk(on_error=could_not_list):
        relative = folder.relative_to(data_path)
        # Hidden folders are pruned in place, so the walk never enters them (Path.walk is
        # top-down). Only hidden ones: the "~$" rule is for Word's lock *files*, and a
        # folder named that way was always walked.
        kept = [sub for sub in folders if not sub.startswith(".")]
        ignored += len(folders) - len(kept)
        folders[:] = kept
        for name in names:
            path = folder / name
            if _ignored(relative / name):
                ignored += 1
            elif path.is_symlink():
                symlinks.append(path)
            elif path.is_file():
                files.append(path)
    return CorpusListing(
        files=sorted(files),
        symlinks=sorted(symlinks),
        ignored=ignored,
        unreadable=sorted(unreadable),
    )


#: An absolute path inside an error message: a slash at the start, or after a space, a
#: quote, a bracket or "=", up to the next space, quote, bracket, comma or colon.
_ABSOLUTE_PATH = re.compile(r"(?<![^\s'\"(<=\[])/[^\s'\"<>()\[\],:]+")


def describe_error(error: BaseException, config: RagConfig) -> str:
    """``Type: message`` for the report and the log, with no absolute path in it.

    An ``OSError``'s text names the path it failed on, and a loader's error the file it
    could not read. Paths under the corpus, or under ``paths.state``, become relative to
    it. Any other absolute path is cut to its last part. S2-7 returns failures over HTTP
    (DEC-18).
    """
    text = f"{type(error).__name__}: {error}"
    roots = {config.paths.data, config.paths.state}
    # Longest first, in case one root holds the other. A filesystem root is never stripped.
    for root in sorted(roots, key=lambda path: len(str(path)), reverse=True):
        if root != Path(root.anchor):
            text = text.replace(f"{root}{os.sep}", "").replace(str(root), root.name)
    return _ABSOLUTE_PATH.sub(lambda match: Path(match.group()).name or "/", text)


class IngestionRunningError(Exception):
    """Another ingestion on this host holds the writer lock (DEC-17, DEC-19)."""


class StateUnusableError(Exception):
    """``paths.state``, or the writer lock in it, is not this process's to use: another user's
    files, as when the host's CLI and a container run under different uids (S3-9, caveat 33).
    Nothing was read or written."""


class IndexInTheWayError(Exception):
    """Something in Qdrant takes the alias's name: a real collection named like it, or an
    alias of something else. ``rag-ingest`` never switches away from it or deletes it
    (:func:`rag_qa.vectorstore.in_the_way`)."""


@contextmanager
def _writer_lock(state: Path) -> Iterator[None]:
    """Hold the one-writer lock for the ``with`` body, or raise at once.

    An advisory ``flock(2)`` on ``ingest.lock`` in ``paths.state``: one writer per folder,
    whichever collection it writes (DEC-19). Compose bind-mounts the same folder, so the
    host's CLI and a container's API share it (S3-9). It guards an alias only among the
    writers that share the folder: another checkout, or a run with ``RAG_STATE_PATH``
    elsewhere, takes a lock of its own, and its recovery can delete this run's new
    generation, the alias with it once switched (S3-2's second review, caveat 36).

    It is ``flock``, never ``fcntl.lockf``: a ``flock`` lock belongs to the open file, so a
    second open in the same process (the API's ingest thread) is refused too, and closing
    some other descriptor of the file never drops it. POSIX ``lockf`` locks belong to the
    process, so they fail on both counts (verified in S2-6). Closing the file releases the
    lock, and so does the process ending, however it ends.

    The folder is created if missing. A folder or lock file this process may not write, which
    another uid created, is :class:`StateUnusableError`, not a traceback (S3-9).
    """
    path = state / LOCK_FILE
    with ExitStack() as stack:
        # Only the folder and the open are judged here: a PermissionError from the run the
        # lock guards is that run's own, and propagates as it is.
        try:
            state.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(open(path, "a"))  # "a": created if missing, not emptied
        except PermissionError:
            raise StateUnusableError(
                f"cannot use {path}: permission denied. Every process that writes this index "
                f"must run as the same user, since they share this folder; in the compose "
                f'stack the app runs as RAG_UID:RAG_GID from .env (README, "Deployment").'
            ) from None
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise IngestionRunningError(
                f"another ingestion is running on this host ({path.name} is locked). "
                f"Wait for it to finish, then run rag-ingest again."
            ) from None
        yield


@dataclass(frozen=True)
class CorpusFile:
    """A corpus file a loader is mapped to."""

    path: Path  # absolute, for reading
    name: str  # corpus-relative and POSIX: the manifest key and its chunks' ``source``
    state: FileState


@dataclass(frozen=True)
class CorpusScan:
    """The corpus as one run sees it."""

    files: list[CorpusFile]  # in walk order, the order v0.2 loaded and embedded them in
    unhashed: frozenset[str]  # files a loader is mapped to whose bytes could not be read
    unlisted: tuple[str, ...]  # corpus-relative folders that could not be listed


def scan_corpus(config: RagConfig, report: IngestReport) -> CorpusScan:
    """Walk the corpus and fingerprint each file a loader is mapped to (DEC-17).

    A file's fingerprint is the sha256 of its bytes plus its loader's reference and
    identity, and its splitter's identity: its extension's own, else the default (S3-4).
    Whatever the walk passes over goes into ``report`` and the log: files with no loader,
    files above ``max_file_mb`` (with their size, and never hashed), symlinks, ignored
    entries, and folders it cannot list. A file whose bytes cannot be read is a document
    failure, recorded here too.
    """
    data_path = config.paths.data
    listing = discover_files(data_path)
    report.ignored = listing.ignored
    for link in listing.symlinks:
        name = link.relative_to(data_path).as_posix()
        logger.info("  - Skipped %s (symlink, not followed)", name)
        report.symlinks.append(name)
    unlisted = []
    for folder, error in listing.unreadable:
        name = folder.relative_to(data_path).as_posix()
        logger.warning("  - Cannot list %s/: %s", name, error)
        report.failed.append((f"{name}/", error))  # the slash: a folder, not a file
        unlisted.append(name)

    ingestion = config.pipeline.ingestion
    loaders = ingestion.loaders
    refs = {*loaders.values(), ingestion.splitter, *ingestion.splitters.values()}
    identities = {ref: spec_identity(config.component(ref).spec()) for ref in refs}
    max_file_mb = report.max_file_mb = ingestion.max_file_mb
    limit = None if max_file_mb is None else _exact_mb(max_file_mb)
    files, unhashed = [], set()
    for path in listing.files:
        name = path.relative_to(data_path).as_posix()
        extension = path.suffix.lower()
        ref = loaders.get(extension)
        if ref is None:
            logger.info("  - Skipped %s (no loader configured for this file type)", name)
            report.skipped.append(name)
            continue
        try:
            name.encode("utf-8")  # the name goes into chunk IDs, the manifest and JSON
        except UnicodeEncodeError:
            # One such file must not abort the run (NFR-7): it fails on its own, named
            # with its undecodable bytes escaped so the report and the log can print it.
            shown = name.encode("utf-8", "backslashreplace").decode("utf-8")
            error = "UnicodeEncodeError: the file name is not valid UTF-8; rename the file"
            logger.warning("  - Cannot index %s: %s", shown, error)
            report.failed.append((shown, error))
            continue
        try:
            size = path.stat().st_size
            if limit is not None and size > limit * MEGABYTE:
                # Before the hash: a limit is there so that a huge file is never read.
                shown = _megabytes(size, limit)
                logger.info("  - Skipped %s (%s MB, above %s)", name, shown, _limit(max_file_mb))
                report.too_large.append((name, size))
                continue
            sha256 = file_sha256(path)
        except OSError as e:
            error = describe_error(e, config)
            logger.warning("  - Cannot read %s: %s", name, error)
            report.failed.append((name, error))
            unhashed.add(name)
            continue
        splitter = identities[ingestion.splitter_for(extension)]
        state = FileState(sha256, ref, identities[ref], splitter)
        files.append(CorpusFile(path, name, state))
    report.found = len(files) + len(unhashed)
    return CorpusScan(files=files, unhashed=frozenset(unhashed), unlisted=tuple(unlisted))


@dataclass(frozen=True)
class _Identities:
    """The embedder, the default splitter and the sparse encoder the config asks for, as
    the manifest records them at the top level."""

    embedder_ref: str
    embedder: str
    splitter: SplitterRecord
    sparse: SparseRecord | None

    @classmethod
    def of(cls, config: RagConfig) -> "_Identities":
        ingestion = config.pipeline.ingestion
        return cls(
            embedder_ref=ingestion.embedder,
            embedder=embedder_identity(config.component(ingestion.embedder).spec()),
            splitter=SplitterRecord(
                ref=ingestion.splitter,
                identity=spec_identity(config.component(ingestion.splitter).spec()),
            ),
            sparse=configured_sparse(config),
        )

    def changed_since(self, manifest: Manifest) -> str | None:
        """Why ``manifest``'s index cannot be updated with these, or ``None``.

        Not the splitter (S3-4): each document records its own, so :func:`diff` re-embeds
        the documents a changed splitter chunks, and the rest keep their chunks. DEC-17
        rebuilt in full here, when one splitter chunked every document.

        The sparse encoder does rebuild in full (S3-5): one appearing or going changes the
        generation's vector configuration, and another one, or another
        :data:`~rag_qa.sparse.SPARSE_VERSION`, changes every sparse vector. A renamed entry
        with the same spec changes nothing.
        """
        if manifest.embedder.identity != self.embedder:
            compared = _compared(manifest.embedder.ref, self.embedder_ref)
            return f"the embedder is not the one that built the index ({compared})"
        if manifest.chunking != CHUNKING_VERSION:
            return (
                f"this version makes chunks differently (chunking version "
                f"{manifest.chunking} then, {CHUNKING_VERSION} now)"
            )
        return _sparse_changed(manifest.sparse, self.sparse)


def _sparse_changed(then: SparseRecord | None, now: SparseRecord | None) -> str | None:
    """Why an index with sparse record ``then`` cannot be updated to ``now``, or ``None``."""
    if same_sparse(then, now):
        return None
    if then is None and now is not None:
        return f"a sparse encoder is now set ({now.ref}), and the index has no sparse vectors"
    if now is None and then is not None:
        return f"no sparse encoder is set now, and the index has {then.ref}'s sparse vectors"
    assert then is not None and now is not None
    if then.version != now.version:
        return (
            f"this version makes sparse vectors differently (sparse version {then.version} "
            f"then, {now.version} now)"
        )
    compared = _compared(then.ref, now.ref)
    return f"the sparse encoder is not the one that built the index ({compared})"


def _compared(then: str, now: str) -> str:
    """Two references, for a reason: the same name with another identity says so."""
    return f"{now}, whose identity has changed since" if then == now else f"{then} then, {now} now"


@dataclass
class _Plan:
    """What a run does, decided before any document is loaded."""

    load: list[CorpusFile]  # what to load, split and embed, in walk order
    live: Manifest | None = None  # what an update starts from; None in a full rebuild
    base: OpenGeneration | None = None  # the live generation in memory, for an update
    remove: tuple[str, ...] = ()  # documents whose chunks go
    hold: frozenset[str] = frozenset()  # documents left as they are: unreadable this run
    relabel: dict[str, str] = field(default_factory=dict)  # unchanged, but a renamed loader
    rebuild: str | None = None  # why the index is rebuilt in full; None for an update
    embeddings: Embeddings | None = None  # built already, when deciding needed it

    @property
    def idle(self) -> bool:
        """Whether an update has nothing to publish: no document to (re-)embed or remove,
        and no loader reference to rewrite."""
        return self.rebuild is None and not (self.load or self.remove or self.relabel)


def _plan(
    config: RagConfig,
    store: QdrantStore,
    scan: CorpusScan,
    report: IngestReport,
    *,
    rebuild: bool,
) -> _Plan:
    """Decide between an update, a full rebuild and nothing to do (:attr:`_Plan.idle`)."""
    if rebuild:
        return _Plan(load=scan.files, rebuild="--rebuild was given")
    found = live_index(store)
    if isinstance(found, str):
        return _Plan(load=scan.files, rebuild=found)
    generation, live = found
    changed = _Identities.of(config).changed_since(live)
    if changed is not None:
        return _Plan(load=scan.files, rebuild=changed)
    # Checked on every update, a run that changes nothing included: a generation that does
    # not hold what its manifest says must be rebuilt, never reported up to date (S2-6's
    # second review). It costs no model, only reading the point IDs.
    base = _open_live(store, generation, live, config)
    if isinstance(base, str):
        return _Plan(load=scan.files, rebuild=base)

    files = {file.name: file.state for file in scan.files}
    changes = diff(live, files)
    hold = frozenset(
        name
        for name in live.documents
        if name in scan.unhashed or any(name.startswith(f"{f}/") for f in scan.unlisted)
    )
    remove = tuple(name for name in changes.removed if name not in hold)
    pending = {*changes.added, *changes.changed}
    relabel = {
        name: files[name].loader
        for name in changes.unchanged
        if live.documents[name].loader != files[name].loader
    }
    embeddings = None
    if pending:
        # The identity cannot see the weights: a model replaced under the same spec can
        # make vectors of another size, which Qdrant would refuse on every run, once the
        # run had embedded. Probed before anything is prepared, so a rebuild embeds once.
        embeddings = build_embedder(config)
        size = len(embeddings.embed_documents([DIMENSION_PROBE])[0])
        if size != live.embedder.dimension:
            reason = (
                f"the embedder now makes {size}-dimension vectors, but the index holds "
                f"{live.embedder.dimension}-dimension ones"
            )
            return _Plan(load=scan.files, rebuild=reason, embeddings=embeddings)
    report.unchanged, report.kept = len(changes.unchanged), len(hold)
    if pending or remove or relabel:
        counts = _nonzero(
            (len(changes.added), "added"),
            (len(changes.changed), "changed"),
            (len(remove), "removed"),
            (len(changes.unchanged), "unchanged"),
        )
        logger.info("Updating the index: %s.", counts)
    return _Plan(
        load=[file for file in scan.files if file.name in pending],
        live=live,
        base=base,
        remove=remove,
        hold=hold,
        relabel=relabel,
        embeddings=embeddings,
    )


def _open_live(
    store: QdrantStore, generation: str, manifest: Manifest, config: RagConfig
) -> OpenGeneration | str:
    """The live generation's point IDs, for an update, or why it cannot be updated.

    It must hold exactly the chunks its manifest's documents derive to (DEC-19). Otherwise
    chunks the manifest does not count would be copied into every generation for good, or
    a document the manifest counts would answer with chunks it no longer has. Checked
    before anything is embedded, so a rebuild never embeds twice.

    Qdrant that cannot be used stops the run (:class:`StoreUnavailableError`): it says
    nothing about the index, so it must not cost a rebuild.
    """
    try:
        opened = open_generation(store, generation)
    except StoreUnavailableError:
        raise
    # Deliberately broad: whatever else stops the generation being read (it was deleted
    # since, the server's own errors) means the same thing, a rebuild from the corpus.
    except Exception as e:  # noqa: BLE001
        return f"the index cannot be read ({describe_error(e, config)})"
    listed = manifest.chunk_ids()
    if opened.ids != listed:
        return (
            f"the manifest and its generation disagree: {len(listed - opened.ids)} "
            f"chunk(s) counted but missing, {len(opened.ids - listed)} held but not counted"
        )
    return opened


def _embed_with_progress(embeddings: Embeddings, texts: list[str]) -> list[list[float]]:
    # Embedding is the longest step of ingestion and is otherwise silent. Turn on
    # the embedder's own progress bar for this instance only: the query path
    # builds a separate instance, so rag-query stays quiet, and the config itself
    # is never modified. Embedders without the switch simply run without a bar.
    # Here rather than at build time, so the one-text dimension probe draws none.
    # Not between JSON log lines (S3-7): a bar there is noise a log reader cannot parse.
    if hasattr(embeddings, "show_progress") and logs.current_format() != logs.JSON:
        embeddings.show_progress = True
    return embeddings.embed_documents(texts)


def _load(
    config: RagConfig, file: CorpusFile, report: IngestReport, ingested_at: str
) -> list[Document] | None:
    """One document's pages with the SRS §7.3 metadata, or ``None`` when it failed to load.

    The loaders keep their contract (``source`` is the path as given); this rewrites
    ``source`` to the corpus-relative name and adds ``source_sha256`` and ``ingested_at``.
    """
    try:
        loader = build_loader(config, file.path)
    except (ImportError, TypeError) as e:
        # Same for every file of this type: a config problem, not a document one.
        raise ConfigError(
            f"Cannot build the loader {file.state.loader!r} (needed for {file.name}): {e}"
        ) from e
    if loader is None:  # the scan mapped a loader to this suffix, so it cannot be None
        raise ConfigError(f"No loader is configured for {file.name}")

    logger.info("  - Loading %s with %s", file.name, type(loader).__name__)
    try:
        docs: list[Document] = loader.load()
    # Deliberately broad (NFR-7): reading one file must not abort the run, and
    # a bad file raises from many unrelated families — pypdf's errors,
    # BadZipFile, KeyError, XML ParseError (a SyntaxError), UnicodeDecodeError,
    # OSError, all seen on real bad inputs (S1-4). It is not silent: the error
    # and its type are recorded, logged, and fail the run at the end.
    # KeyboardInterrupt and SystemExit are not Exceptions and still stop it.
    except Exception as e:  # noqa: BLE001
        error = describe_error(e, config)
        logger.warning("    Error loading %s: %s", file.name, error)
        report.failed.append((file.name, error))
        return None
    for doc in docs:
        doc.metadata.update(
            source=file.name, source_sha256=file.state.sha256, ingested_at=ingested_at
        )
    logger.info("    %s", _counted(len(docs), "page/section", "pages/sections"))
    return docs


@dataclass
class _Prepared:
    """The prepare phase's output: the new manifest entries and the chunks to embed."""

    records: dict[str, DocumentRecord] = field(default_factory=dict)
    ids: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    metadatas: list[dict[str, Any]] = field(default_factory=list)
    failed: set[str] = field(default_factory=set)


def _prepare(config: RagConfig, plan: _Plan, report: IngestReport) -> _Prepared:
    """Load and split each document to (re-)embed. Its chunks are embedded afterwards, in
    one call, as v0.2 embedded them (:func:`_update`)."""
    ingested_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    ingestion = config.pipeline.ingestion
    # One instance of each splitter in use, built before any document is loaded: its
    # extension's own (S3-4), else the default.
    splitters: dict[str, Any] = {}
    for file in plan.load:
        extension = file.path.suffix.lower()
        ref = ingestion.splitter_for(extension)
        if ref not in splitters:
            splitters[ref] = build_splitter(config, extension)
    prepared = _Prepared()
    for file in plan.load:
        docs = _load(config, file, report, ingested_at)
        if docs is None:
            prepared.failed.add(file.name)
            continue
        report.documents += len(docs)
        splitter = splitters[ingestion.splitter_for(file.path.suffix.lower())]
        chunks = splitter.split_documents(docs)
        ids = [chunk_id(file.name, file.state.sha256, i) for i in range(len(chunks))]
        prepared.ids += ids
        prepared.texts += [chunk.page_content for chunk in chunks]
        prepared.metadatas += [chunk.metadata for chunk in chunks]
        prepared.records[file.name] = DocumentRecord(
            sha256=file.state.sha256,
            loader=file.state.loader,
            loader_identity=file.state.loader_identity,
            splitter=file.state.splitter,  # the walk's, so the next diff compares like with like
            chunks=len(ids),
            ingested_at=ingested_at,
        )
    return prepared


def _update(config: RagConfig, store: QdrantStore, plan: _Plan, report: IngestReport) -> None:
    """Prepare, embed, apply and publish what ``plan`` says; fill in ``report``."""
    wanted = _Identities.of(config)
    encoder = build_sparse_encoder(config)  # before any work: a bad spec stops the run here
    live = plan.live
    with tracing.span(tracing.INGEST_PREPARE) as span:
        started = time.perf_counter()
        prepared = _prepare(config, plan, report)
        report.load_s = time.perf_counter() - started
        span.set_attributes(
            {tracing.INGEST_PAGES: report.documents, tracing.CHUNKS: len(prepared.texts)}
        )
    report.chunks = len(prepared.texts)
    if live is None:  # a full rebuild
        if not prepared.texts:
            # A fresh index needs a chunk; the live one, if any, is left as it is.
            logger.info("Nothing to index: no document yielded any text.")
            return
        report.added = len(prepared.records)
        documents = dict(prepared.records)
        delete: list[str] = []
    else:
        replaced = [name for name in prepared.records if name in live.documents]
        report.kept += len(prepared.failed & live.documents.keys())
        if not prepared.records and not plan.remove and not plan.relabel:
            logger.info("Nothing to publish: every document to update failed.")
            return
        report.added = len(prepared.records) - len(replaced)
        report.changed = len(replaced)
        report.removed = len(plan.remove)
        documents = {
            # A renamed loader with the same spec: the chunks stand, the reference moves.
            name: record.model_copy(update={"loader": plan.relabel[name]})
            if name in plan.relabel
            else record
            for name, record in live.documents.items()
            if name not in plan.remove and name not in prepared.records
        } | prepared.records
        delete = [cid for name in (*plan.remove, *replaced) for cid in live.chunk_ids_of(name)]

    vectors: list[list[float]] = []
    embeddings: Embeddings | None = None
    if prepared.texts:  # a run that only deletes never loads the embedding model
        logger.info("Embedding %s...", _counted(len(prepared.texts), "chunk", "chunks"))
        embeddings = plan.embeddings if plan.embeddings is not None else build_embedder(config)
    # The embedding alone, as embed_s times it: the model's load is not NFR-3's.
    with tracing.span(tracing.INGEST_EMBED, {tracing.CHUNKS: len(prepared.texts)}):
        started = time.perf_counter()
        if embeddings is not None:
            # One call over every chunk, in walk order: sentence-transformers sorts a call's
            # texts by length before batching, so these are the batches v0.2 embedded, and a
            # full rebuild reproduces its vectors exactly.
            vectors = _embed_with_progress(embeddings, prepared.texts)
        # The BM25 vectors beside them (DEC-20, S3-5): arithmetic on the texts, no model.
        sparse = None if encoder is None else encoder.encode_documents(prepared.texts)
        report.embed_s = time.perf_counter() - started
    dimension = len(vectors[0]) if live is None else live.embedder.dimension
    manifest = Manifest(
        generation="",  # write_generation names it after the collection it creates
        chunking=CHUNKING_VERSION,
        embedder=EmbedderRecord(
            ref=wanted.embedder_ref, identity=wanted.embedder, dimension=dimension
        ),
        splitter=wanted.splitter,
        sparse=wanted.sparse,
        store=STORE,
        documents=dict(sorted(documents.items())),
    )
    with tracing.span(tracing.INGEST_PUBLISH, {DB_SYSTEM_NAME: tracing.QDRANT}) as span:
        started = time.perf_counter()
        published = write_generation(
            store,
            manifest,
            base=plan.base,
            delete=delete,
            add=Embedded(
                ids=prepared.ids,
                texts=prepared.texts,
                metadatas=prepared.metadatas,
                vectors=vectors,
                sparse=sparse,
            ),
        )
        report.write_s = time.perf_counter() - started
        report.published = published.generation
        report.points = sum(record.chunks for record in manifest.documents.values())
        span.set_attributes(
            {DB_COLLECTION_NAME: published.generation, tracing.INGEST_POINTS: report.points}
        )
    logger.info(
        "Published %s: %s, %s.",
        published.generation,
        _counted(len(manifest.documents), "document", "documents"),
        _counted(report.points, "chunk", "chunks"),
        extra={
            "generation": published.generation,
            "documents": len(manifest.documents),
            "points": report.points,
            "pages_loaded": report.documents,
            "chunks_embedded": report.chunks,
            "load_s": round(report.load_s, 3),
            "embed_s": round(report.embed_s, 3),
            "write_s": round(report.write_s, 3),
            **{name: round(rate, 2) for name, rate in report.rates().items()},
        },
    )
    try:
        recover(store)  # prune: the previous generation stays, older ones go
    except StoreError as e:
        # Best effort: the new generation is live already, and the next run retries.
        logger.warning("Could not remove an old generation: %s", e)


def ingest(
    config: RagConfig,
    *,
    rebuild: bool = False,
    store: QdrantStore | None = None,
    on_locked: Callable[[], None] | None = None,
) -> IngestReport:
    """Bring the index up to date with the corpus; see the module docstring.

    ``store`` is :func:`rag_qa.components.build_store`'s, built here when not given.
    ``on_locked`` is called once the run holds the writer lock, before it changes anything:
    the API's job is "running" from then on (S3-8).
    Raises ``FileNotFoundError`` (no corpus folder), :class:`CorpusUnreadableError`,
    :class:`IndexInTheWayError`, :class:`IngestionRunningError`, :class:`StateUnusableError`,
    :class:`ConfigError` and :class:`~rag_qa.vectorstore.StoreUnavailableError` (Qdrant cannot
    be used, at any point) with nothing published. Any other exception propagates, also with nothing
    published. While tracing is on, the run is a ``rag.ingest`` span (the module docstring).
    """
    with tracing.span(tracing.INGEST, {tracing.INGEST_REBUILD: rebuild}) as span:
        _check_corpus(config.paths.data)  # before the lock, so a mistyped path writes nothing
        if store is not None:
            report = _ingest(config, store, rebuild=rebuild, on_locked=on_locked)
        else:
            own = build_store(config)
            try:
                report = _ingest(config, own, rebuild=rebuild, on_locked=on_locked)
            finally:
                own.close()
        _record(span, report)
        return report


def _record(span: Span, report: IngestReport) -> None:
    """A run's counts on its span: the report's, never a document's name or text."""
    span.set_attributes(
        {
            tracing.INGEST_FULL: report.rebuild is not None,
            tracing.INGEST_PAGES: report.documents,
            tracing.CHUNKS: report.chunks,
            tracing.INGEST_POINTS: report.points,
            tracing.INGEST_ADDED: report.added,
            tracing.INGEST_CHANGED: report.changed,
            tracing.INGEST_REMOVED: report.removed,
            tracing.INGEST_KEPT: report.kept,
            tracing.INGEST_FAILED: len(report.failed),
        }
    )
    if report.published is not None:
        span.set_attribute(DB_COLLECTION_NAME, report.published)


def _ingest(
    config: RagConfig,
    store: QdrantStore,
    *,
    rebuild: bool,
    on_locked: Callable[[], None] | None = None,
) -> IngestReport:
    report = IngestReport()
    blocked = in_the_way(store)
    if blocked is not None:
        # A switch would take its name, or recovery its data, without a word: refuse.
        raise IndexInTheWayError(
            f"{store.where} {blocked}. rag-ingest never switches away from it or deletes "
            f"it: remove it in Qdrant yourself, or set RAG_QDRANT_COLLECTION to another name."
        )
    with _writer_lock(config.paths.state):
        if on_locked is not None:
            on_locked()
        leftovers = recover(store)
        if leftovers:
            logger.info("Removed what an earlier run left behind: %s", ", ".join(leftovers))
        with tracing.span(tracing.INGEST_SCAN) as span:
            scan = scan_corpus(config, report)
            span.set_attribute(tracing.INGEST_FILES, len(scan.files))
        if not scan.files and not scan.unhashed:
            return report  # nothing to index: the live index, if any, is left as it is
        plan = _plan(config, store, scan, report, rebuild=rebuild)
        if plan.rebuild is not None:
            logger.info("Full rebuild: %s.", plan.rebuild)
            report.rebuild = plan.rebuild
        elif plan.idle:
            if report.failed:
                logger.info("Nothing changed apart from the documents that could not be read.")
            else:
                logger.info("Nothing changed: the index is up to date.")
            return report
        _update(config, store, plan, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-ingest",
        description="Bring the vector index up to date with the corpus: only new and "
        "changed files are loaded, chunked and embedded.",
        epilog="Exit status: 0 the index matches the corpus; 1 a document or folder could "
        "not be read (an update keeps their previous chunks), nothing was indexed, or an "
        "unexpected error (shown with a traceback); 2 could not start (configuration or "
        "usage error, another ingestion is running, a state folder this user may not write, "
        "or something in the alias's way), or "
        "Qdrant could not be used, which publishes nothing.",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help=f"config file to use (default: ${ENV_CONFIG}, then ./config.yaml)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="re-embed every document into a fresh index instead of updating it (an "
        "embedder change rebuilds in full anyway, and a splitter change re-embeds the "
        "documents it splits)",
    )
    return parser


def _failure_note(report: IngestReport) -> str:
    """What became of the index, for the error line after a partial failure."""
    if report.rebuild is not None or report.found == 0:
        return "The index was rebuilt without them." if report.published else "Nothing was indexed."
    changed = "The index was updated" if report.published else "Nothing else changed"
    # "If they had any": a new file that fails has no previous chunks to keep.
    return (
        f"{changed}; the failed documents kept their previous chunks, if they had any, and "
        f"are retried next run."
    )


def outcome(report: IngestReport) -> tuple[int, str | None]:
    """The exit status a finished run earns, and its error line, if any.

    The rule ``rag-ingest`` exits by, shared with the API's ingest jobs (S2-7), which
    report the same status as their ``exit_code``. The line names no path.
    """
    if report.failed:
        return EXIT_RUN_FAILED, (
            f"{len(report.failed)} item(s) could not be read (listed above). "
            f"{_failure_note(report)}"
        )
    if not report.found:
        return EXIT_RUN_FAILED, "No documents were loaded."
    if report.rebuild is not None and report.published is None:
        return EXIT_RUN_FAILED, "Nothing was indexed: no document had any text."
    return EXIT_OK, None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``rag-ingest``). Returns the exit status; see the module docstring."""
    args = build_parser().parse_args(argv)  # --help and usage errors exit here, before any work
    # The progress is the log, on stderr: the message alone in a terminal, as it always
    # read, JSON lines otherwise (S3-7). pypdf's own warnings stay quiet, for the process.
    try:
        logs.configure_logging()
    except logs.LogSettingsError as e:
        print(f"Error: invalid log settings: {e}", file=sys.stderr)
        return EXIT_CANNOT_START
    try:
        tracing.configure("rag-ingest")
    except tracing.TraceSettingsError as e:
        print(f"Error: invalid trace settings: {e}", file=sys.stderr)
        return EXIT_CANNOT_START
    try:
        # Flushed, so a run piped into tee keeps these lines in order with the log's.
        print("--- Starting Document Ingestion Engine ---", flush=True)
        return _run(args)
    finally:
        tracing.shutdown()  # the run's spans, however it ended


def _run(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
        store = build_store(config)
        store.check()  # Qdrant first: before the corpus is read or a model loads (DEC-19)
        # The CLI's own line, not the log: it names the configured folder in full, which
        # the log and the report (both returned over HTTP in S2-7) never do.
        print(f"Loading documents from '{config.paths.data}'...", flush=True)
        report = ingest(config, rebuild=args.rebuild, store=store)
    except (
        ConfigError,
        FileNotFoundError,
        CorpusUnreadableError,
        IndexInTheWayError,
        IngestionRunningError,
        StateUnusableError,
        StoreUnavailableError,
    ) as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_CANNOT_START

    summary = report.summary()
    if summary:  # empty when there was nothing at all to count
        print()
        print(summary)
    status, error = outcome(report)
    if error is not None:
        print(f"Error: {error}", file=sys.stderr)
        return status
    if report.published is None:
        print(f"--- Ingestion Complete. Nothing changed; {store.where} is up to date ---")
    else:
        print(f"--- Ingestion Complete. Published {report.published} as {store.where} ---")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
