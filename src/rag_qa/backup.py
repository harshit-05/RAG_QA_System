"""``rag-backup``: back up the index, list the backups, and restore one (DEC-25, S3-10).

A backup is a snapshot of the live generation, which is never written again once published, so
it is consistent without pausing anything. A restore is one more generation and one more
alias switch, so what :mod:`rag_qa.vectorstore` guarantees of a publish holds for it: all or
nothing, with the generation it replaces kept as the previous one.

- ``rag-backup create`` writes two files to ``paths.backups/<collection>/``: the snapshot, and
  beside it a JSON *sidecar* with its sha256, the generation, the whole manifest, Qdrant's
  version and the time. It then keeps the newest ``--keep`` backups. Both files are made under
  hidden names and only then renamed, the sidecar last, so a backup that has a sidecar is whole.
  Only their owner reads them: a snapshot holds the corpus's text.
  Only backups it named itself, of the size their sidecar gives, are counted or deleted.
- ``rag-backup list`` shows what is on disk, newest first. It asks Qdrant nothing.
- ``rag-backup restore FILE`` publishes a backup.

**The order of a restore.** Everything that can refuse it comes first, and reads only: the
file's sha256; the sidecar's manifest, which must load and suit the config
(:func:`rag_qa.components.index_mismatch`); the server's version
(:func:`rag_qa.vectorstore.version_problem`); and the alias, which must be ours
(:func:`rag_qa.vectorstore.in_the_way`), since a switch replaces whatever it names.
``--dry-run`` stops there. Then, under the writer lock to the end: recover, upload, switch,
recover. The first recovery deletes what an earlier run left, a generation newer than the
live one above all: after the switch it would count as the previous one, and the generation
just replaced would be deleted in its place (S3-10's plan).

**The writer lock** (:mod:`rag_qa.writer_lock`) is ``rag-ingest``'s, held by ``create`` too, so
that no recovery deletes the generation while it is copied. A second writer exits 2 at once.

``rag-backup`` exit codes: **0** done; **1** it failed after it started: an error of Qdrant's, a
damaged download, a full disk. A failed ``create`` adds no backup and removes none, and a failed
``restore`` leaves the live index as it was, unless it says that it published, or that it cannot
tell (the alias switch failed, and so did reading the alias back). **2** it could not
start, and changed nothing: a configuration or usage error, Qdrant out of reach, another writer
running, no index to back up, or a backup that must not be restored here.
"""

import argparse
import json
import logging
import os
import re
import shlex
import signal
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any, Final, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, ValidationError

from rag_qa.components import build_store, index_mismatch
from rag_qa.config import ConfigError, load_config
from rag_qa.manifest import Manifest, ManifestError, file_sha256, manifest_payload, parse_manifest
from rag_qa.observability import logs
from rag_qa.schema import RagConfig
from rag_qa.settings import ENV_CONFIG
from rag_qa.vectorstore import (
    QdrantStore,
    StoreError,
    StoreUnavailableError,
    in_the_way,
    live_index,
    recover,
    restore,
    server_version,
    snapshot,
    version_problem,
)
from rag_qa.writer_lock import IngestionRunningError, StateUnusableError, writer_lock

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CANNOT_START = 2

#: How many backups ``create`` keeps unless ``--keep`` says otherwise.
KEEP: Final = 7
SNAPSHOT_SUFFIX: Final = ".snapshot"
SIDECAR_SUFFIX: Final = ".json"
#: The end of a file being written, whose name also starts with a dot.
PARTIAL_SUFFIX: Final = ".part"
#: Backup names start with their time, so they sort in the order they were made.
_STAMP: Final = "%Y%m%dT%H%M%S%fZ"
#: The stack's name for its Qdrant (``config.docker.yaml``), which its host cannot resolve, and
#: the address ``compose.yaml`` publishes it on there: a command a person runs uses that one.
STACK_HOST: Final = "qdrant"
STACK_PUBLISHED_URL: Final = "http://127.0.0.1:6333"

logger = logging.getLogger(__name__)


class BackupRefusedError(Exception):
    """The command cannot start: nothing was changed. The message says why."""


class BackupFailedError(Exception):
    """The command failed after it started. The message says what became of the index."""


class Sidecar(BaseModel):
    """What the JSON file beside a snapshot holds."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: Literal[1] = 1
    created: str  # UTC, ISO 8601
    collection: str
    generation: str
    qdrant: str  # the version of the server that made the snapshot
    sha256: str
    size: int
    #: The generation's whole manifest, as JSON. Parsed apart (:func:`parse_manifest`), so that
    #: a backup of another manifest version is still listed, and refused with its own reason.
    manifest: dict[str, Any]


@dataclass(frozen=True)
class Backup:
    """A snapshot on disk, and its sidecar."""

    path: Path
    sidecar: Sidecar


# ---- the files -----------------------------------------------------------------------------


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(SIDECAR_SUFFIX)


def read_backup(path: Path) -> Backup:
    """The backup whose snapshot is ``path``, its bytes not yet checked. Raises
    :class:`BackupRefusedError` when either file is missing or the sidecar cannot be read."""
    if path.suffix != SNAPSHOT_SUFFIX:
        raise BackupRefusedError(f"{path} is not a backup: name its {SNAPSHOT_SUFFIX} file")
    try:
        is_file = path.is_file()
    except OSError as e:
        raise BackupRefusedError(f"cannot read {path}: {e.strerror or e}") from e
    if not is_file:
        raise BackupRefusedError(f"there is no backup {path}")
    beside = _sidecar_path(path)
    try:
        return Backup(path, Sidecar.model_validate_json(beside.read_bytes()))
    except OSError as e:
        raise BackupRefusedError(
            f"cannot read {beside}, the file that describes {path.name}: {e.strerror or e}. "
            f"Copy the two together"
        ) from e
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise BackupRefusedError(
            f"{beside} does not describe a backup: {where + ': ' if where else ''}{first['msg']}"
        ) from e


def find_backups(folder: Path) -> tuple[list[Backup], list[str]]:
    """The backups in ``folder``, newest first, and why each other snapshot there is not one.
    Raises ``OSError`` for a folder that exists and cannot be listed."""
    found, problems = [], []
    try:
        names = os.listdir(folder)  # glob would call an unreadable folder empty
    except FileNotFoundError:
        names = []
    for name in sorted(names, reverse=True):
        if name.startswith(".") or not name.endswith(SNAPSHOT_SUFFIX):
            continue
        try:
            found.append(read_backup(folder / name))
        except BackupRefusedError as e:
            problems.append(str(e))
    return found, problems


def _sync(folder: Path) -> None:
    """Make the renames and deletions in ``folder`` last through a power cut."""
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_new(path: Path, text: str) -> None:
    """Write ``path``, a new file only its owner reads, fsynced."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())


def _ours(backup: Backup, collection: str) -> bool:
    """Whether ``backup`` is under the name ``create`` gave it, and whole. A renamed copy sorts
    anywhere, and a truncated one is no backup to keep in place of another."""
    name = rf"\d{{8}}T\d{{12}}Z-{re.escape(collection)}--gen-.+{re.escape(SNAPSHOT_SUFFIX)}"
    try:
        size = backup.path.stat().st_size
    except OSError:
        return False
    return re.fullmatch(name, backup.path.name) is not None and size == backup.sidecar.size


def _prune(folder: Path, collection: str, made: Path, keep: int) -> list[Path]:
    """Delete all but the ``keep`` newest backups of ``collection`` in ``folder``, never
    ``made``, the one this run wrote; return the snapshots deleted. Any other file is neither
    counted nor deleted."""
    others = [
        backup.path
        for backup in find_backups(folder)[0]
        if backup.path != made and _ours(backup, collection)
    ]
    gone = others[keep - 1 :]
    for path in gone:
        # The sidecar first: a crash between the two leaves a snapshot that is no backup,
        # which `list` names, and never a sidecar that describes nothing.
        _sidecar_path(path).unlink(missing_ok=True)
        path.unlink(missing_ok=True)
    if gone:
        _sync(folder)
    return gone


# ---- create --------------------------------------------------------------------------------


@contextmanager
def _failing(what: str) -> Iterator[None]:
    """Turn an error of the store's or the disk's into :class:`BackupFailedError`, once the
    command has started. ``what`` says what became of things."""
    try:
        yield
    except StoreError as e:
        raise BackupFailedError(f"{e}. {what}") from e
    except OSError as e:
        raise BackupFailedError(f"{e.strerror or e}: {e.filename or 'a file'}. {what}") from e


def create(config: RagConfig, store: QdrantStore, *, keep: int = KEEP) -> tuple[Backup, list[Path]]:
    """Back up ``store``'s live generation, then keep the newest ``keep`` backups; return the new
    one and the snapshots deleted (the module docstring)."""
    with writer_lock(config.paths.state):
        found = live_index(store)
        if isinstance(found, str):
            raise BackupRefusedError(f"there is nothing to back up: {found}")
        generation, manifest = found
        version = server_version(store)
        folder = config.paths.backups / store.collection
        try:
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as e:
            raise BackupRefusedError(f"cannot write to {folder}: {e.strerror or e}") from e
        with _failing("No backup was made"):
            for left in folder.glob(f".*{PARTIAL_SUFFIX}"):
                left.unlink(missing_ok=True)  # a crash's, since the lock is ours
            now = datetime.now(UTC)
            path = folder / f"{now.strftime(_STAMP)}-{generation}{SNAPSHOT_SUFFIX}"
            beside = _sidecar_path(path)
            partial = [p.with_name(f".{p.name}{PARTIAL_SUFFIX}") for p in (path, beside)]
            try:
                sha256 = snapshot(store, generation, partial[0])
                sidecar = Sidecar(
                    created=now.isoformat(timespec="seconds").replace("+00:00", "Z"),
                    collection=store.collection,
                    generation=generation,
                    qdrant=version,
                    sha256=sha256,
                    size=partial[0].stat().st_size,
                    manifest=manifest_payload(manifest),
                )
                text = json.dumps(sidecar.model_dump(mode="json"), indent=2, ensure_ascii=False)
                _write_new(partial[1], f"{text}\n")
                os.replace(partial[0], path)
                try:
                    os.replace(partial[1], beside)
                except BaseException:
                    path.unlink(missing_ok=True)  # without its sidecar it is no backup
                    raise
                _sync(folder)
            finally:
                for left in partial:
                    left.unlink(missing_ok=True)
        with _failing(f"The backup {path} was made, but older ones may remain"):
            gone = _prune(folder, store.collection, path, keep)
    return Backup(path, sidecar), gone


# ---- restore -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Restored:
    """What :func:`restore_backup` published: its generation, and the one it replaced, which is
    ``None`` when the alias named nothing. ``removed`` says that one could not be used, and
    was deleted."""

    generation: str
    replaced: str | None
    removed: bool = False


def checked(config: RagConfig, store: QdrantStore, path: Path) -> tuple[Backup, Manifest]:
    """The backup at ``path`` and its manifest, once nothing stands against restoring it. Reads
    only. Raises :class:`BackupRefusedError`, and the store's errors."""
    backup = read_backup(path)
    sidecar = backup.sidecar
    try:
        found = file_sha256(path)
    except OSError as e:
        raise BackupRefusedError(f"cannot read {path}: {e.strerror or e}") from e
    if found != sidecar.sha256:
        raise BackupRefusedError(
            f"{path} is damaged: its sha256 is {found}, and its sidecar says {sidecar.sha256}"
        )
    try:
        manifest = parse_manifest(sidecar.manifest)
    except ManifestError as e:
        raise BackupRefusedError(f"the manifest of {path} cannot be used: {e}") from e
    mismatch = index_mismatch(config, manifest)
    if mismatch is not None:
        raise BackupRefusedError(
            f"the index in {path} {mismatch.problem}. Restore a backup this config made, or run "
            f"{mismatch.rebuild}"
        )
    problem = version_problem(sidecar.qdrant, server_version(store))
    if problem is not None:
        raise BackupRefusedError(f"{path} cannot be restored to {store.url}: {problem}")
    blocked = in_the_way(store)
    if blocked is not None:
        raise BackupRefusedError(
            f"{store.where} {blocked}. rag-backup never switches away from it: remove it in "
            f"Qdrant yourself, or set RAG_QDRANT_COLLECTION to another name"
        )
    return backup, manifest


def restore_backup(config: RagConfig, store: QdrantStore, path: Path) -> Restored:
    """Publish the backup at ``path`` as the live index (the module docstring)."""
    backup, manifest = checked(config, store, path)
    with writer_lock(config.paths.state):
        replaced = store.alias_target()
        unpublished = "Nothing was published: the live index is as it was"
        with _failing(unpublished):
            leftovers = recover(store)
        if leftovers:
            logger.info("Removed what an earlier run left behind: %s", ", ".join(leftovers))
        try:
            published = restore(store, path, manifest, sha256=backup.sidecar.sha256)
        except StoreError as e:
            if e.outcome_unknown:
                unpublished = (
                    f"It is not known whether the restored index was published. Before "
                    f"restoring again, see which generation {store.collection} names (it was "
                    f"{replaced or 'none'}): a second restore over a published one would delete "
                    f"that one.\n  {aliases_command(store)}\nA generation newer than that one "
                    f"means the restore is live"
                )
            raise BackupFailedError(f"{e}. {unpublished}") from e
        except OSError as e:
            raise BackupFailedError(
                f"{e.strerror or e}: {e.filename or 'a file'}. {unpublished}"
            ) from e
        pruned: list[str] = []
        try:
            pruned = recover(store)  # prune: the replaced generation stays, older ones go
        except StoreError as e:
            # Best effort, as in rag-ingest: the restored index is live, and the next run retries.
            logger.warning("Could not remove an old generation: %s", e)
    return Restored(published.generation, replaced, removed=replaced in pruned)


def _curl(store: QdrantStore, path: str, *, post: bool = False) -> str:
    """A ``curl`` of ``path`` for a person to run, on the host when this is the stack's
    container. It names the key's variable, never the key, and shows why it failed."""
    url = store.url.rstrip("/")
    if urlsplit(url).hostname == STACK_HOST:
        url = STACK_PUBLISHED_URL
    method = " -X POST" if post else ""
    return f'curl -sS{method} {shlex.quote(url + path)} -H "api-key: $RAG_QDRANT_API_KEY"'


def aliases_command(store: QdrantStore) -> str:
    """The shell command that shows which generation each alias names."""
    return _curl(store, "/aliases")


def switch_command(store: QdrantStore, generation: str) -> str:
    """The shell command that points the alias at ``generation``: one request, which Qdrant
    applies whole. It names the key's variable, never the key."""
    names = {"alias_name": store.collection}
    actions = {
        "actions": [
            {"delete_alias": names},
            {"create_alias": {"collection_name": generation, **names}},
        ]
    }
    return (
        f"{_curl(store, '/collections/aliases', post=True)} "
        f"-H 'content-type: application/json' -d {shlex.quote(json.dumps(actions))}"
    )


# ---- the command ---------------------------------------------------------------------------


def _keep(value: str) -> int:
    try:
        keep = int(value)
    except ValueError:
        keep = 0
    if keep < 1:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number of backups, 1 or more")
    return keep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-backup",
        description="Back up the vector index, list the backups, and restore one.",
        epilog="Exit status: 0 done; 1 failed after it started; 2 could not start, with nothing "
        "changed (configuration or usage error, Qdrant out of reach, another ingestion, backup "
        "or restore running, no index to back up, or a backup that must not be restored here).",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help=f"config file to use (default: ${ENV_CONFIG}, then ./config.yaml)",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    make = commands.add_parser("create", help="back up the live index")
    make.add_argument(
        "--keep",
        type=_keep,
        default=KEEP,
        metavar="N",
        help="then keep the newest N backups and delete the others (default: %(default)s)",
    )
    commands.add_parser("list", help="show the backups on disk, newest first")
    back = commands.add_parser(
        "restore", help="publish a backup as the live index, keeping the one it replaces"
    )
    back.add_argument("file", type=Path, metavar="FILE", help="the backup's .snapshot file")
    back.add_argument(
        "--dry-run",
        action="store_true",
        help="check the backup, the config, the server and the alias, and change nothing",
    )
    return parser


def _megabytes(size: int) -> str:
    return f"{size / 1_000_000:.1f} MB"


def _chunks(manifest: dict[str, Any]) -> str:
    """How many documents and chunks a sidecar's manifest lists, or that it cannot be read."""
    try:
        documents = parse_manifest(manifest).documents.values()
    except ManifestError:
        return "a manifest this version cannot read"
    return f"{len(documents)} documents, {sum(record.chunks for record in documents)} chunks"


def _list(folder: Path) -> int:
    try:
        backups, problems = find_backups(folder)
    except OSError as e:
        raise BackupRefusedError(f"cannot list {folder}: {e.strerror or e}") from e
    for problem in problems:
        print(f"Not a backup: {problem}.", file=sys.stderr)
    if not backups:
        print(f"No backups in {folder}.", file=sys.stderr)
    for backup in backups:
        sidecar = backup.sidecar
        print(
            f"{sidecar.created}  {_megabytes(sidecar.size)}  {_chunks(sidecar.manifest)}, "
            f"Qdrant {sidecar.qdrant}\n  {backup.path}"
        )
    return EXIT_OK


def _create(config: RagConfig, store: QdrantStore, keep: int) -> int:
    backup, gone = create(config, store, keep=keep)
    sidecar = backup.sidecar
    print(
        f"Backed up {sidecar.generation} ({_chunks(sidecar.manifest)}, "
        f"{_megabytes(sidecar.size)}) to {backup.path}"
    )
    if gone:
        print(f"Deleted {len(gone)} older backup(s), to keep {keep}.")
    return EXIT_OK


def _restore(config: RagConfig, store: QdrantStore, path: Path, *, dry_run: bool) -> int:
    if dry_run:
        backup, _ = checked(config, store, path)
        print(
            f"{path} can be restored as {store.where}: {_chunks(backup.sidecar.manifest)}, "
            f"backed up {backup.sidecar.created}. Nothing was changed."
        )
        return EXIT_OK
    done = restore_backup(config, store, path)
    print(f"Restored {path} as {done.generation}, now live in {store.where}.")
    if done.replaced is None:
        print("It replaced nothing: no index was live.")
    elif done.removed:
        print(f"It replaced {done.replaced}, which could not be used and was deleted.")
    else:
        print(
            f"It replaced {done.replaced}, which is kept until the next publish. To switch "
            f"back:\n  {switch_command(store, done.replaced)}"
        )
    print("Run rag-ingest to bring it up to date with the corpus.")
    return EXIT_OK


def _terminated(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


@contextmanager
def _stopping_cleanly() -> Iterator[None]:
    """Let SIGTERM, which ``systemctl stop``, a shutdown and ``docker stop`` send, unwind the
    command, so that its ``finally`` blocks delete the server's copy of a snapshot."""
    before = signal.signal(signal.SIGTERM, _terminated)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (``rag-backup``). Returns the exit status; see the module docstring."""
    args = build_parser().parse_args(argv)
    try:
        logs.configure_logging()
    except logs.LogSettingsError as e:
        print(f"Error: invalid log settings: {e}", file=sys.stderr)
        return EXIT_CANNOT_START
    try:
        config = load_config(args.config)
        store = build_store(config)  # sends no request
        try:
            if args.command == "list":
                return _list(config.paths.backups / store.collection)
            store.check()
            with _stopping_cleanly():
                if args.command == "create":
                    return _create(config, store, args.keep)
                return _restore(config, store, args.file, dry_run=args.dry_run)
        finally:
            store.close()
    except (
        BackupRefusedError,
        ConfigError,
        IngestionRunningError,
        StateUnusableError,
        StoreUnavailableError,
    ) as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_CANNOT_START
    except (BackupFailedError, StoreError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
