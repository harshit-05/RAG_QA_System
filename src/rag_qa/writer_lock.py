"""The one-writer lock that ``rag-ingest``, the API's ingest jobs and ``rag-backup`` share
(DEC-17, DEC-19, DEC-25). Out of :mod:`rag_qa.ingest` since S3-10, so a backup takes it without
loading the ingestion half. Loads the standard library only.
"""

import fcntl
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Final

#: The writer lock's file, in ``paths.state``. Named before backups shared it, and kept: a
#: process of an earlier version still running holds the lock under this name.
LOCK_FILE: Final = "ingest.lock"


class IngestionRunningError(Exception):
    """Another writer on this host holds the writer lock (DEC-17, DEC-19): an ingestion, or
    since S3-10 a backup or a restore."""


class StateUnusableError(Exception):
    """``paths.state``, or the writer lock in it, is not this process's to use: another user's
    files, as when the host's CLI and a container run under different uids (S3-9, caveat 33).
    Nothing was read or written."""


@contextmanager
def writer_lock(state: Path) -> Iterator[None]:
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
                f"another ingestion, backup or restore is running on this host ({path.name} is "
                f"locked). Wait for it to finish, then try again."
            ) from None
        yield
