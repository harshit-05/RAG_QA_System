"""``rag-backup`` (S3-10, DEC-25), hermetically: the files, the refusals and their order, the
lock and what is kept.

Local mode has no snapshots, so :func:`stand_in` replaces the store's two snapshot calls: a
"snapshot" is the generation's points as JSON, and "restoring" one publishes them as a new
generation, as the server does. The real calls are in ``test_vectorstore.py``, over a fake
transport, and in ``test_qdrant_server.py``, on a server.
"""

import fcntl
import hashlib
import json
import os
import signal
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    COLLECTION,
    MakeConfig,
    generations,
    live_generation,
    published,
    use_fakes,
)
from qdrant_client import QdrantClient, models

from rag_qa import backup, ingest, vectorstore
from rag_qa.config import load_config
from rag_qa.manifest import Manifest
from rag_qa.vectorstore import Embedded, Published, QdrantStore, StoreError, StoreUnavailableError
from rag_qa.writer_lock import LOCK_FILE


@dataclass
class Host:
    """A host with an index of ``sample_corpus``, in the test's in-memory Qdrant."""

    config: Path
    client: QdrantClient
    corpus: Path

    @property
    def folder(self) -> Path:
        return load_config(self.config).paths.backups / COLLECTION

    @property
    def snapshots(self) -> list[Path]:
        """The backups' snapshots, oldest first."""
        return sorted(self.folder.glob("*.snapshot"))

    def run(self, *args: str) -> int:
        return backup.main(["--config", str(self.config), *args])

    def ingest(self, name: str, text: str) -> str:
        (self.corpus / name).write_text(text)
        assert ingest.main(["--config", str(self.config)]) == 0
        return live_generation(self.client)

    def state(self) -> tuple[list[str], str | None]:
        """Every generation, and the one the alias names."""
        live = live_generation(self.client) if published(self.client) else None
        return generations(self.client), live

    def texts(self) -> set[str]:
        found, _ = self.client.scroll(live_generation(self.client), limit=1000)
        return {(p.payload or {})["page_content"] for p in found}


def stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    def snapshot(store: QdrantStore, generation: str, dest: Path) -> str:
        points, _ = store.client.scroll(generation, limit=1000, with_vectors=True)
        data = json.dumps([[str(p.id), p.vector, p.payload] for p in points]).encode()
        descriptor = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as out:
            out.write(data)
        return hashlib.sha256(data).hexdigest()

    def restore(store: QdrantStore, path: Path, manifest: Manifest, *, sha256: str) -> Published:
        points = json.loads(path.read_bytes())
        add = Embedded(
            ids=[i for i, _, _ in points],
            texts=[payload["page_content"] for _, _, payload in points],
            metadatas=[payload["metadata"] for _, _, payload in points],
            vectors=[vector["dense"] for _, vector, _ in points],
        )
        return vectorstore.write_generation(store, manifest, base=None, delete=[], add=add)

    monkeypatch.setattr(backup, "snapshot", snapshot)
    monkeypatch.setattr(backup, "restore", restore)


@pytest.fixture
def host(
    fake_rag: Path, qdrant: QdrantClient, sample_corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> Host:
    stand_in(monkeypatch)
    monkeypatch.setattr(backup, "server_version", lambda store: "1.19.2")
    return Host(fake_rag, qdrant, sample_corpus)


def edit_sidecar(path: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    beside = path.with_suffix(".json")
    data = json.loads(beside.read_text())
    edit(data)
    beside.write_text(json.dumps(data))


# ---- create and list -----------------------------------------------------------------------


def test_create_writes_a_snapshot_and_its_sidecar_for_their_owner_only(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    before = host.state()
    assert host.run("create") == 0
    (path,) = host.snapshots
    data = json.loads(path.with_suffix(".json").read_text())
    live = live_generation(host.client)
    assert (data["generation"], data["collection"], data["qdrant"]) == (live, COLLECTION, "1.19.2")
    assert data["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert data["size"] == path.stat().st_size
    assert data["manifest"]["generation"] == live
    assert {p.stat().st_mode & 0o777 for p in host.folder.iterdir()} == {0o600}
    assert host.folder.stat().st_mode & 0o777 == 0o700
    assert len(list(host.folder.iterdir())) == 2  # nothing half-written left
    assert host.state() == before  # a backup changes nothing on the server
    assert str(path) in capsys.readouterr().out


def test_create_keeps_the_newest_and_leaves_what_is_not_a_backup(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    host.folder.mkdir(parents=True)
    stray = host.folder / "20200101T000000000000Z-by-hand.snapshot"
    stray.write_bytes(b"x")
    for _ in range(4):
        assert host.run("create", "--keep", "2") == 0
    assert len(host.snapshots) == 3 and stray in host.snapshots
    assert len(list(host.folder.glob("*.json"))) == 2
    capsys.readouterr()
    assert host.run("list") == 0
    out, err = capsys.readouterr()
    newest, older = [str(p) for p in reversed(host.snapshots) if p != stray]
    assert out.index(newest) < out.index(older)
    assert "Not a backup" in err and stray.name in err


def test_create_never_deletes_the_backup_it_just_made(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    # After a clock that ran ahead was set back, the new backup sorts as the oldest.
    assert host.run("create") == 0
    (ahead,) = host.snapshots
    for suffix in (".snapshot", ".json"):
        later = f"29991231T235959999999Z{ahead.stem[ahead.stem.index('-') :]}{suffix}"
        ahead.with_suffix(suffix).rename(host.folder / later)
    assert host.run("create", "--keep", "1") == 0
    (kept,) = host.snapshots
    assert not kept.name.startswith("2999")


@pytest.mark.parametrize("error", [StoreError("boom"), OSError(28, "No space left on device")])
def test_a_create_that_fails_adds_nothing_deletes_nothing_and_exits_1(
    host: Host,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    assert host.run("create") == 0
    before = sorted(host.folder.iterdir())

    def failing(store: QdrantStore, generation: str, dest: Path) -> str:
        dest.write_bytes(b"half")
        raise error

    monkeypatch.setattr(backup, "snapshot", failing)
    assert host.run("create", "--keep", "1") == 1
    assert "No backup was made" in capsys.readouterr().err
    assert sorted(host.folder.iterdir()) == before


def test_create_clears_what_a_killed_run_left(host: Host) -> None:
    host.folder.mkdir(parents=True)
    (host.folder / ".20261229T000000000000Z-x.snapshot.part").write_bytes(b"half")
    assert host.run("create") == 0
    assert len(list(host.folder.iterdir())) == 2


def test_with_no_index_there_is_nothing_to_back_up(
    make_config: MakeConfig, qdrant: QdrantClient, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(make_config(use_fakes))
    assert backup.main(["--config", config, "create"]) == 2
    assert "nothing to back up: there is no index yet" in capsys.readouterr().err
    assert backup.main(["--config", config, "list"]) == 0
    assert "No backups in" in capsys.readouterr().err


@pytest.mark.parametrize("keep", ["0", "-1", "many"])
def test_keep_is_one_or_more(host: Host, keep: str) -> None:
    with pytest.raises(SystemExit) as exc:
        host.run("create", "--keep", keep)
    assert exc.value.code == 2


def test_list_asks_qdrant_nothing(
    host: Host, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert host.run("create") == 0
    capsys.readouterr()

    def down(self: QdrantStore) -> None:
        raise StoreUnavailableError("Qdrant is down")

    monkeypatch.setattr(QdrantStore, "check", down)
    assert host.run("list") == 0
    assert "5 documents, 7 chunks, Qdrant 1.19.2" in capsys.readouterr().out
    assert host.run("create") == 2


# ---- restore -------------------------------------------------------------------------------


def test_a_restore_publishes_the_backup_and_keeps_what_it_replaced(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    first = live_generation(host.client)
    texts = host.texts()
    assert host.run("create") == 0
    second = host.ingest("new.txt", "Added after the backup.")
    assert host.texts() != texts
    capsys.readouterr()
    assert host.run("restore", str(host.snapshots[0])) == 0
    kept, live = host.state()
    assert host.texts() == texts
    # What was live is the previous generation now. The older one, here the good one, goes.
    assert live is not None and kept == [second, live] and first not in kept
    out = capsys.readouterr().out
    assert f"It replaced {second}" in out
    # The printed command switches back: one request that deletes and creates the alias.
    body = out.split(" -d '")[1].split("'")[0]
    assert json.loads(body) == {
        "actions": [
            {"delete_alias": {"alias_name": COLLECTION}},
            {"create_alias": {"collection_name": second, "alias_name": COLLECTION}},
        ]
    }
    assert "$RAG_QDRANT_API_KEY" in out


def test_a_restore_first_removes_a_generation_newer_than_the_live_one(host: Host) -> None:
    # This host's own state on 2026-12-29: a complete fake generation newer than the live one.
    # Without a recovery before the switch, it would count as the previous one, and the real
    # generation would be deleted in its place.
    real = live_generation(host.client)
    assert host.run("create") == 0
    fake = host.ingest("fake.txt", "Seven fake points.")
    store = QdrantStore(url="http://q", collection=COLLECTION, client=host.client)
    vectorstore._switch(store, real)  # as the maintainer pointed it back
    assert host.state() == ([real, fake], real)
    assert host.run("restore", str(host.snapshots[0])) == 0
    kept, live = host.state()
    assert kept == [real, live] and live not in (real, fake)


def test_a_lost_live_generation_is_restored_beside_the_previous_one(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    previous = live_generation(host.client)
    live = host.ingest("new.txt", "Added.")
    texts = host.texts()
    assert host.run("create") == 0
    host.client.delete_collection(live)
    host.client.update_collection_aliases(  # the server deletes the alias with its target
        change_aliases_operations=[
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=COLLECTION))
        ]
    )
    assert host.run("restore", str(host.snapshots[0])) == 0
    kept, restored = host.state()
    assert kept == [previous, restored] and host.texts() == texts
    assert "It replaced nothing" in capsys.readouterr().out


def damage(host: Host, path: Path) -> None:
    path.write_bytes(path.read_bytes()[:-1])


def lose_the_sidecar(host: Host, path: Path) -> None:
    path.with_suffix(".json").unlink()


def spoil_the_sidecar(host: Host, path: Path) -> None:
    path.with_suffix(".json").write_text("{}")


def other_manifest_version(host: Host, path: Path) -> None:
    edit_sidecar(path, lambda data: data["manifest"].update(version=99))


def other_embedder(host: Host, path: Path) -> None:
    edit_sidecar(path, lambda data: data["manifest"]["embedder"].update(identity="another"))


def newer_server(host: Host, path: Path) -> None:
    edit_sidecar(path, lambda data: data.update(qdrant="1.21.0"))


def alias_of_something_else(host: Host, path: Path) -> None:
    host.client.create_collection("theirs", vectors_config={})
    vectorstore._switch(
        QdrantStore(url="http://q", collection=COLLECTION, client=host.client), "theirs"
    )


REFUSALS: list[tuple[Callable[[Host, Path], None], str]] = [
    (damage, "is damaged"),
    (lose_the_sidecar, "Copy the two together"),
    (spoil_the_sidecar, "does not describe a backup"),
    (other_manifest_version, "unknown manifest version 99"),
    (other_embedder, "was built with a different embedder"),
    (newer_server, "was taken on Qdrant 1.21.0"),
    (alias_of_something_else, "is an alias of 'theirs'"),
]


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(("spoil", "why"), REFUSALS, ids=[f.__name__ for f, _ in REFUSALS])
def test_a_refused_restore_changes_nothing_at_all(
    host: Host,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    spoil: Callable[[Host, Path], None],
    why: str,
    dry_run: bool,
) -> None:
    # Every refusal comes before the recovery, which deletes: an orphan it would remove is
    # there, and must still be there afterwards. Nor is the lock taken.
    assert host.run("create") == 0
    (path,) = host.snapshots
    orphan = f"{COLLECTION}--gen-29991231T235959999999Z-0badf00d"
    host.client.create_collection(orphan, vectors_config={})
    spoil(host, path)
    before = host.state()

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a refused restore got past its refusals")

    monkeypatch.setattr(backup, "writer_lock", never)
    monkeypatch.setattr(backup, "recover", never)
    monkeypatch.setattr(backup, "restore", never)
    assert host.run("restore", str(path), *(["--dry-run"] if dry_run else [])) == 2
    assert why in capsys.readouterr().err
    assert host.state() == before and orphan in before[0]


def test_a_dry_run_of_a_good_backup_changes_nothing_either(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    assert host.run("create") == 0
    host.client.create_collection(
        f"{COLLECTION}--gen-29991231T235959999999Z-0badf00d", vectors_config={}
    )
    before = host.state()
    assert host.run("restore", str(host.snapshots[0]), "--dry-run") == 0
    assert "Nothing was changed" in capsys.readouterr().out
    assert host.state() == before


@pytest.mark.parametrize("name", ["missing.snapshot", "sidecar.json"])
def test_a_file_that_is_no_backup_is_refused(host: Host, tmp_path: Path, name: str) -> None:
    (tmp_path / "sidecar.json").write_text("{}")
    assert host.run("restore", str(tmp_path / name)) == 2


def test_a_restore_that_fails_leaves_the_live_index_and_exits_1(
    host: Host, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert host.run("create") == 0
    before = host.state()

    def failing(*args: Any, **kwargs: Any) -> Any:
        raise StoreUnavailableError("Qdrant went away")

    monkeypatch.setattr(backup, "restore", failing)
    assert host.run("restore", str(host.snapshots[0])) == 1
    err = capsys.readouterr().err
    assert "Qdrant went away" in err and "the live index is as it was" in err
    assert host.state() == before


def test_a_restore_whose_switch_is_unknown_does_not_say_nothing_was_published(
    host: Host, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert host.run("create") == 0
    before = live_generation(host.client)

    def unknown(*args: Any, **kwargs: Any) -> Any:
        error = StoreUnavailableError("Qdrant went away")
        error.outcome_unknown = True
        raise error

    monkeypatch.setattr(backup, "restore", unknown)
    assert host.run("restore", str(host.snapshots[0])) == 1
    err = capsys.readouterr().err
    assert "not known whether" in err and "as it was" not in err
    assert f"it was {before}" in err and "/aliases" in err


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        ("http://qdrant:6333", "http://127.0.0.1:6333"),
        ("http://127.0.0.1:16333/", "http://127.0.0.1:16333"),
        ("https://qdrant.example.com", "https://qdrant.example.com"),
    ],
)
def test_the_printed_commands_reach_qdrant_from_the_host(
    qdrant: QdrantClient, monkeypatch: pytest.MonkeyPatch, url: str, shown: str
) -> None:
    monkeypatch.setenv("RAG_QDRANT_URL", url)  # it overrides the store's own
    store = QdrantStore(url=url, collection=COLLECTION, client=qdrant)
    assert f"curl -sS -X POST {shown}/collections/aliases " in backup.switch_command(store, "g")
    assert f"curl -sS {shown}/aliases " in backup.aliases_command(store)


def test_the_published_address_is_compose_s_and_the_docker_config_s() -> None:
    root = Path(__file__).resolve().parent.parent
    assert f"http://{backup.STACK_HOST}:6333" in (root / "config.docker.yaml").read_text()
    published_on = backup.STACK_PUBLISHED_URL.removeprefix("http://")
    assert f'"{published_on}:6333"' in (root / "compose.yaml").read_text()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
@pytest.mark.parametrize("command", ["list", "restore"])
def test_a_folder_that_cannot_be_read_is_refused_not_called_empty(
    host: Host, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    assert host.run("create") == 0
    (path,) = host.snapshots
    capsys.readouterr()
    host.folder.chmod(0o000)
    try:
        args = [command] if command == "list" else [command, str(path)]
        assert host.run(*args) == 2
    finally:
        host.folder.chmod(0o700)
    out = capsys.readouterr()
    assert "Permission denied" in out.err and "No backups" not in out.err


def test_a_sidecar_that_cannot_be_put_in_place_leaves_no_snapshot(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.replace

    def second_fails(source: Path, dest: Path) -> None:
        if str(dest).endswith(".json"):
            raise OSError(28, "No space left on device")
        real(source, dest)

    monkeypatch.setattr(backup.os, "replace", second_fails)
    assert host.run("create") == 1
    assert list(host.folder.iterdir()) == []


def test_a_prune_that_fails_says_the_backup_was_made(
    host: Host, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(*args: Any) -> Any:
        raise OSError(13, "Permission denied", "an-old-one")

    monkeypatch.setattr(backup, "_prune", failing)
    assert host.run("create") == 1
    assert "was made, but older ones may remain" in capsys.readouterr().err
    assert len(host.snapshots) == 1


def test_a_failed_prune_after_the_switch_is_still_a_restore(
    host: Host, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert host.run("create") == 0
    before = live_generation(host.client)
    calls = []

    def second_fails(store: QdrantStore) -> list[str]:
        calls.append(live_generation(host.client))
        if len(calls) == 2:
            raise StoreError("boom")
        return []

    monkeypatch.setattr(backup, "recover", second_fails)
    assert host.run("restore", str(host.snapshots[0])) == 0
    assert calls[0] == before != calls[1]  # before the switch, then after it
    assert "Could not remove an old generation" in capsys.readouterr().err


@pytest.mark.parametrize("broken", ["incomplete", "a chunk short"])
def test_a_restore_over_an_unusable_live_generation_keeps_the_good_one(
    host: Host, capsys: pytest.CaptureFixture[str], broken: str
) -> None:
    good = live_generation(host.client)
    assert host.run("create") == 0
    bad = host.ingest("new.txt", "Added.")
    if broken == "incomplete":
        host.client.update_collection(bad, metadata={vectorstore.COMPLETE_KEY: False})
    else:  # an upload onto the alias: the points change, the metadata stays
        (point, *_), _ = host.client.scroll(bad, limit=1)
        host.client.delete(bad, points_selector=models.PointIdsList(points=[point.id]))
    capsys.readouterr()
    assert host.run("restore", str(host.snapshots[0])) == 0
    kept, live = host.state()
    assert kept == [good, live]
    out = capsys.readouterr().out
    assert f"It replaced {bad}, which could not be used and was deleted" in out
    assert "curl" not in out


def test_keep_counts_and_deletes_only_whole_backups_under_its_own_names(host: Host) -> None:
    assert host.run("create") == 0
    (first,) = host.snapshots
    renamed = host.folder / "zz-before-upgrade.snapshot"
    truncated = host.folder / first.name.replace(first.name[:4], "2999")
    for copy in (renamed, truncated):
        copy.write_bytes(first.read_bytes()[: None if copy == renamed else -1])
        copy.with_suffix(".json").write_bytes(first.with_suffix(".json").read_bytes())
    assert host.run("create", "--keep", "2") == 0
    assert {renamed, truncated, first} < set(host.snapshots) and len(host.snapshots) == 4


def test_sigterm_unwinds_the_command(host: Host, monkeypatch: pytest.MonkeyPatch) -> None:
    cleaned = []

    def terminated(store: QdrantStore, generation: str, dest: Path) -> str:
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            raise AssertionError("SIGTERM did not stop the command")
        finally:
            cleaned.append(generation)

    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(backup, "snapshot", terminated)
    with pytest.raises(SystemExit) as exc:
        host.run("create")
    assert exc.value.code == 128 + signal.SIGTERM and cleaned
    assert list(host.folder.iterdir()) == [] and signal.getsignal(signal.SIGTERM) == before


# ---- the lock ------------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["create", "restore"])
def test_another_writer_stops_the_command_with_exit_2(
    host: Host, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    assert host.run("create") == 0
    before = (host.state(), host.snapshots)
    args = [command] if command == "create" else [command, str(host.snapshots[0])]
    with open(load_config(host.config).paths.state / LOCK_FILE, "a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        assert host.run(*args) == 2
        assert "is running on this host" in capsys.readouterr().err
        assert host.run("list") == 0  # it reads files only
    assert (host.state(), host.snapshots) == before


@pytest.mark.parametrize("command", ["create", "restore"])
def test_an_ingestion_is_refused_throughout(
    host: Host, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    # Design review 1: with the lock taken only to switch, an ingest starting mid-restore
    # would delete the uploaded generation, or publish over it.
    assert host.run("create") == 0
    refused = []
    steps = {"create": ["snapshot", "_prune"], "restore": ["recover", "restore"]}[command]
    for step in steps:
        real = getattr(backup, step)

        def during(*args: Any, real: Any = real, **kwargs: Any) -> Any:
            refused.append(ingest.main(["--config", str(host.config)]))
            return real(*args, **kwargs)

        monkeypatch.setattr(backup, step, during)
    args = [command] if command == "create" else [command, str(host.snapshots[0])]
    assert host.run(*args) == 0
    assert set(refused) == {2} and len(refused) >= 2
