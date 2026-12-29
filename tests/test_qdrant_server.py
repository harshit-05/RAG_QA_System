"""The store against a real Qdrant server: what local mode cannot show (DEC-19, §3.5).

Local mode is a reimplementation in Python. It applies a failing alias batch halfway, keeps
a ``null`` metadata key, hands vectors back at another precision, and decides ties by its
own stable sort. So the alias switch, recovery, the metadata round trip, the copy and the
cut rule are shown here too, on the server.

Skipped unless ``RAG_TEST_QDRANT_URL`` names a server (conftest): CI's ``eval-retrieval``
job runs them against its service container, with ``pytest -m qdrant_server``. Each test
works under a collection name of its own, and removes everything under it afterwards, so it
never touches an index on the same server.
"""

import hashlib
import secrets
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import QDRANT_TEST_URL, MakeConfig, use_fakes
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from test_vectorstore import (
    ENCODER,
    HYBRID,
    QUERY_1,
    SPARSE_RECORD,
    FixedEmbeddings,
    chunks_of,
    doc,
    manifest,
    publish,
    publish_hybrid,
    sparse_tied_collection,
    texts_of,
    tied_collection,
)

from rag_qa import backup, ingest, vectorstore
from rag_qa.manifest import chunk_id, manifest_payload
from rag_qa.vectorstore import (
    GenerationGoneError,
    QdrantStore,
    StoreError,
    live_index,
    newest_complete,
    open_generation,
    recover,
    retriever,
    search,
    write_generation,
)

pytestmark = pytest.mark.qdrant_server


@pytest.fixture
def server() -> Iterator[QdrantClient]:
    assert QDRANT_TEST_URL is not None  # the marker's skip guarantees it
    client = QdrantClient(url=QDRANT_TEST_URL, check_compatibility=False, timeout=30)
    yield client
    client.close()


@pytest.fixture
def collection(server: QdrantClient) -> Iterator[str]:
    """A collection name of this test's own; everything under it is removed afterwards."""
    name = f"t_{secrets.token_hex(6)}"
    yield name
    for alias in server.get_aliases().aliases:
        if alias.alias_name.startswith(name):
            server.update_collection_aliases(
                change_aliases_operations=[
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=alias.alias_name)
                    )
                ]
            )
    for found in server.get_collections().collections:
        if found.name.startswith(name):
            for left in server.list_snapshots(found.name):  # unreachable once it has gone
                server.delete_snapshot(found.name, left.name)
            server.delete_collection(found.name)


def store_of(server: QdrantClient, collection: str) -> QdrantStore:
    assert QDRANT_TEST_URL is not None
    return QdrantStore(url=QDRANT_TEST_URL, collection=collection, client=server)


def generations_of(server: QdrantClient, collection: str) -> list[str]:
    prefix = f"{collection}--gen-"
    return sorted(c.name for c in server.get_collections().collections if c.name.startswith(prefix))


def test_the_store_checks_the_server(server: QdrantClient, collection: str) -> None:
    store_of(server, collection).check()


def test_the_alias_switch_and_recovery(server: QdrantClient, collection: str) -> None:
    # The first publish sends the alias's delete too, with no alias to delete: the server
    # accepts it (design review 2). Each later switch is one request; recovery after each
    # leaves the live generation and the previous one.
    store = store_of(server, collection)
    names = []
    for _ in range(4):
        names.append(publish(store, **{"a.txt": 2}))
        recover(store)
    assert store.alias_target() == names[-1]
    assert generations_of(server, collection) == names[-2:]


def test_a_failed_alias_batch_leaves_the_alias_as_it_was(
    server: QdrantClient, collection: str
) -> None:
    # What local mode gets wrong: it applies the delete, then fails the create. The server
    # applies alias actions atomically, which is what the switch relies on.
    store = store_of(server, collection)
    live = publish(store, **{"a.txt": 1})
    with pytest.raises(UnexpectedResponse):
        server.update_collection_aliases(
            change_aliases_operations=[
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=collection)),
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=f"{collection}_missing", alias_name=collection
                    )
                ),
            ]
        )
    assert store.alias_target() == live


def test_with_no_alias_recovery_keeps_every_complete_generation(
    server: QdrantClient, collection: str
) -> None:
    store = store_of(server, collection)
    previous = publish(store, **{"a.txt": 1})
    live = publish(store, **{"a.txt": 1})
    incomplete = f"{collection}--gen-29991231T235959999999Z-0badf00d"
    server.create_collection(incomplete, vectors_config={}, metadata={"complete": False})
    server.delete_collection(live)
    assert store.alias_target() is None  # the server deleted the alias with its target
    assert recover(store) == [incomplete]
    assert generations_of(server, collection) == [previous]
    assert newest_complete(store) == previous


def test_the_manifest_round_trips_whole_through_collection_metadata(
    server: QdrantClient, collection: str
) -> None:
    store = store_of(server, collection)
    written = manifest(**{"a.txt": doc("a.txt", 3), "sub/b.pdf": doc("sub/b.pdf", 2)})
    add = chunks_of("a.txt", 3)
    add = type(add)(
        ids=add.ids + chunks_of("sub/b.pdf", 2).ids,
        texts=add.texts + chunks_of("sub/b.pdf", 2).texts,
        metadatas=add.metadatas + chunks_of("sub/b.pdf", 2).metadatas,
        vectors=add.vectors + chunks_of("sub/b.pdf", 2).vectors,
    )
    generation = write_generation(store, written, base=None, delete=[], add=add).generation
    found = live_index(store)
    assert isinstance(found, tuple)
    assert found[1] == written.model_copy(update={"generation": generation})
    # Marking it complete merged a top-level key; the manifest beside it came back whole.
    held = server.get_collection(generation).config.metadata or {}
    assert held["complete"] is True
    assert held["manifest"] == manifest_payload(found[1])
    # The payload index on metadata.source exists on the server (local mode ignores it).
    assert "metadata.source" in (server.get_collection(generation).payload_schema or {})


def test_a_copy_is_bit_for_bit(server: QdrantClient, collection: str) -> None:
    # An update copies the live generation's points, vectors included: a copy that moved
    # their last bits would let ranks drift from a fresh ingest over successive updates.
    store = store_of(server, collection)
    live = publish(store, **{"a.txt": 50})
    copied = write_generation(
        store,
        manifest(**{"a.txt": doc("a.txt", 50)}),
        base=open_generation(store, live),
        delete=[],
        add=type(chunks_of("a.txt", 0))(ids=[], texts=[], metadatas=[], vectors=[]),
    ).generation

    def vectors(generation: str) -> dict[str, list[float]]:
        found, _ = server.scroll(generation, limit=100, with_vectors=True)
        return {str(p.id): p.vector["dense"] for p in found}  # type: ignore[index]

    assert vectors(copied) == vectors(live)


def test_tied_points_give_one_cut_from_collections_built_in_different_orders(
    server: QdrantClient, collection: str
) -> None:
    # Design review 2: with points tied at a limit, the server kept another set for each
    # insertion order. A tie test must compare builds in different orders: within one
    # collection the server always agreed with itself.
    store = store_of(server, collection)
    orders = [list(range(30)), list(reversed(range(30))), [(i * 7) % 30 for i in range(30)]]
    results = []
    for n, order in enumerate(orders):
        name = f"{collection}_ties_{n}"
        tied_collection(server, name, order)
        results.append([str(p.id) for p in search(store, name, [1.0, 0.0], 10)])
    assert results[0] == results[1] == results[2]


def test_a_search_of_a_deleted_generation_is_gone(server: QdrantClient, collection: str) -> None:
    # The server answers 404, never 500, and the reader resolves the alias again.
    store = store_of(server, collection)
    old = publish(store, **{"a.txt": 1})
    publish(store, **{"a.txt": 1})
    server.delete_collection(old)
    with pytest.raises(GenerationGoneError, match=old):
        search(store, old, [1.0, 1.0, 0.5], 1)


# ---- hybrid retrieval and the sources filter (S3-5, DEC-20) --------------------------------


def test_a_hybrid_query_and_a_filtered_query_on_the_server(
    server: QdrantClient, collection: str
) -> None:
    # The server's IDF and filter, through our two searches and our fusion: the same answer
    # as local mode gives (test_vectorstore.py).
    store = store_of(server, collection)
    texts = ["alpha one", "beta two", "gamma three", "delta four", "zebra five"]
    generation = publish_hybrid(store, **{"a.txt": texts, "b.txt": ["zebra b", "beta b"]})
    params = server.get_collection(generation).config.params
    assert params.sparse_vectors is not None
    assert params.sparse_vectors["bm25"].modifier == models.Modifier.IDF
    found = retriever(store, generation, FixedEmbeddings(), HYBRID, sparse=ENCODER, k=2)
    assert [d.page_content for d in found.invoke("zebra", sources=("a.txt",))] == [
        "zebra five",
        "alpha one",
    ]
    only_b = found.invoke("zebra", sources=("b.txt",))
    assert [d.page_content for d in only_b] == ["zebra b", "beta b"]
    dense = retriever(store, generation, FixedEmbeddings(), {"search_kwargs": {"k": 5}}, k=5)
    assert {d.metadata["source"] for d in dense.invoke("q", sources=("b.txt",))} == {"b.txt"}
    assert found.invoke("zebra", sources=("gone.txt",)) == []


def test_a_fused_tie_across_the_two_lists_is_cut_by_point_id(
    server: QdrantClient, collection: str
) -> None:
    # With prefetch 2, the dense list holds the first two chunks and the sparse list the
    # fifth alone: the first and the fifth both score 1 / (rrf_k + 1). A cut of 1 falls in
    # that tie, and the point ID decides it, whatever the insertion order.
    store = store_of(server, collection)
    texts = ["alpha one", "beta two", "gamma three", "delta four", "zebra five"]
    spec = {**HYBRID, "prefetch": 2}
    results = []
    for order in (texts, list(reversed(texts))):
        parts = texts_of("a.txt", texts)
        ranked = sorted(range(len(texts)), key=lambda i: order.index(texts[i]))
        add = type(parts)(
            ids=[parts.ids[i] for i in ranked],
            texts=[parts.texts[i] for i in ranked],
            metadatas=[parts.metadatas[i] for i in ranked],
            vectors=[parts.vectors[i] for i in ranked],
            sparse=[parts.sparse[i] for i in ranked] if parts.sparse else None,
        )
        records = {"a.txt": doc("a.txt", len(texts))}
        hybrid = manifest(**records).model_copy(update={"sparse": SPARSE_RECORD})
        generation = write_generation(store, hybrid, base=None, delete=[], add=add).generation
        fused = retriever(store, generation, FixedEmbeddings(), spec, sparse=ENCODER, k=1)
        both = retriever(store, generation, FixedEmbeddings(), spec, sparse=ENCODER, k=2)
        results.append(
            ([d.id for d in fused.invoke("zebra")], [d.id for d in both.invoke("zebra")])
        )
    tied = sorted([chunk_id("a.txt", "a" * 64, 0), chunk_id("a.txt", "a" * 64, 4)])
    assert results[0] == results[1] == ([tied[0]], tied)


def test_a_tie_at_each_branch_s_own_cut_gives_one_answer_from_builds_in_different_orders(
    server: QdrantClient, collection: str
) -> None:
    # Design review 2: each branch's cut through tied points is ours. Thirty points tie in
    # both branches; two collections built in different orders must give the same sparse
    # cut, the same dense cut, and so the same fused list (fuse is what the hybrid
    # retriever runs over the two). Within one collection the server always agrees with
    # itself, so only different builds prove anything.
    store = store_of(server, collection)
    results = []
    for n, order in enumerate([list(range(30)), [(i * 7) % 30 for i in range(30)]]):
        name = f"{collection}_sparse_ties_{n}"
        ids = sparse_tied_collection(server, name, order)
        sparse = search(store, name, QUERY_1, 8)
        dense = search(store, name, [1.0, 1.0], 8)
        fused = vectorstore.fuse([dense, sparse], rrf_k=60, limit=8)
        results.append([[str(p.id) for p in found] for found in (sparse, dense, fused)])
    assert results[0] == results[1]
    sparse_cut, dense_cut, _ = results[0]
    assert sparse_cut[5:] == sorted(ids)[:3]  # the 5 that score higher, then ties by ID
    assert dense_cut == sorted([*ids, *sparse_cut[:5]])[:8]  # every dense vector ties


# ---- snapshots: backup and restore (S3-10, DEC-25) ------------------------------------------


def backed_up(store: QdrantStore, dest: Path) -> tuple[str, vectorstore.Manifest, str]:
    """The live generation, its manifest, and its snapshot's sha256, written to ``dest``."""
    live = live_index(store)
    assert isinstance(live, tuple)
    return (*live, vectorstore.snapshot(store, live[0], dest))


def points_of(server: QdrantClient, generation: str) -> dict[str, tuple[object, object]]:
    found, _ = server.scroll(generation, limit=1000, with_payload=True, with_vectors=True)
    return {str(p.id): (p.vector, p.payload) for p in found}


def test_a_snapshot_carries_the_manifest_and_a_restore_is_one_more_generation(
    server: QdrantClient, collection: str, tmp_path: Path
) -> None:
    store = store_of(server, collection)
    generation = publish_hybrid(store, **{"a.txt": ["alpha one", "beta two", "zebra three"]})
    before = points_of(server, generation)
    name, source, sha256 = backed_up(store, tmp_path / "a.snapshot")
    assert name == generation
    assert hashlib.sha256((tmp_path / "a.snapshot").read_bytes()).hexdigest() == sha256
    # The snapshot itself, uploaded as it is, carries the manifest in its metadata.
    raw = f"{collection}_raw"
    with open(tmp_path / "a.snapshot", "rb") as file:
        server.http.snapshots_api.recover_from_uploaded_snapshot(
            raw, wait=True, priority=models.SnapshotPriority.SNAPSHOT, snapshot=file
        )
    held = server.get_collection(raw).config.metadata or {}
    assert held == {"complete": True, "manifest": manifest_payload(source)}

    restored = vectorstore.restore(store, tmp_path / "a.snapshot", source, sha256=sha256).generation
    assert restored > generation
    assert live_index(store) == (restored, source.model_copy(update={"generation": restored}))
    assert points_of(server, restored) == before  # vectors, sparse ones too, and payloads
    info = server.get_collection(restored)
    assert "metadata.source" in (info.payload_schema or {})
    found = retriever(store, restored, FixedEmbeddings(), HYBRID, sparse=ENCODER, k=1)
    assert [d.page_content for d in found.invoke("zebra")] == ["zebra three"]
    # Nothing of ours is left in the server's snapshots folder, and the last one is kept.
    assert server.list_snapshots(generation) == server.list_snapshots(restored) == []
    assert recover(store) == []
    assert generations_of(server, collection) == [generation, restored]


def test_a_lost_live_generation_is_restored_beside_the_previous_one(
    server: QdrantClient, collection: str, tmp_path: Path
) -> None:
    store = store_of(server, collection)
    previous = publish(store, **{"a.txt": 2})
    live = publish(store, **{"a.txt": 3})
    _, source, sha256 = backed_up(store, tmp_path / "a.snapshot")
    server.delete_collection(live)  # and the alias with it
    assert live_index(store) == vectorstore.NO_INDEX
    recover(store)
    restored = vectorstore.restore(store, tmp_path / "a.snapshot", source, sha256=sha256).generation
    recover(store)
    assert store.alias_target() == restored
    assert server.count(restored, exact=True).count == 3
    assert generations_of(server, collection) == [previous, restored]


def test_the_server_refuses_a_file_that_is_not_the_checksum_s(
    server: QdrantClient, collection: str, tmp_path: Path
) -> None:
    store = store_of(server, collection)
    live = publish(store, **{"a.txt": 1})
    _, source, _ = backed_up(store, tmp_path / "a.snapshot")
    with pytest.raises(StoreError, match="400"):
        vectorstore.restore(store, tmp_path / "a.snapshot", source, sha256="0" * 64)
    assert store.alias_target() == live
    assert generations_of(server, collection) == [live]


def test_an_upload_that_cannot_be_recovered_leaves_no_file_on_the_server(
    server: QdrantClient, collection: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = store_of(server, collection)
    live = publish(store, **{"a.txt": 1})
    _, source, _ = backed_up(store, tmp_path / "a.snapshot")
    broken = (tmp_path / "a.snapshot").read_bytes()[:20_000]
    (tmp_path / "a.snapshot").write_bytes(broken)
    names: list[str] = []
    real = vectorstore._drop_upload

    def seen(store: QdrantStore, name: str) -> None:
        names.append(name)
        real(store, name)

    monkeypatch.setattr(vectorstore, "_drop_upload", seen)
    sha256 = hashlib.sha256(broken).hexdigest()
    with pytest.raises(StoreError, match="500"):
        vectorstore.restore(store, tmp_path / "a.snapshot", source, sha256=sha256)
    assert generations_of(server, collection) == [live]
    # Only a collection of its name can list what the upload left.
    (name,) = names
    server.create_collection(name, vectors_config={})
    assert server.list_snapshots(name) == []
    server.delete_collection(name)


@pytest.mark.parametrize("wrong", ["the documents", "the generation"])
def test_a_manifest_that_is_not_the_snapshot_s_publishes_nothing(
    server: QdrantClient, collection: str, tmp_path: Path, wrong: str
) -> None:
    store = store_of(server, collection)
    live = publish(store, **{"a.txt": 1})
    _, source, sha256 = backed_up(store, tmp_path / "a.snapshot")
    edit = {"documents": {"a.txt": doc("a.txt", 9)}} if wrong == "the documents" else {}
    other = source.model_copy(update=edit or {"generation": f"{collection}--gen-x"})
    with pytest.raises(StoreError, match="holds another generation"):
        vectorstore.restore(store, tmp_path / "a.snapshot", other, sha256=sha256)
    assert store.alias_target() == live
    (orphan,) = set(generations_of(server, collection)) - {live}
    assert server.list_snapshots(orphan) == []
    assert recover(store) == [orphan]  # its manifest names another: never complete


def test_an_unpublished_restore_is_removed_even_with_no_alias(
    server: QdrantClient, collection: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With no alias, recovery keeps every complete generation. An upload arrives marked
    # complete, as its source was, but its manifest names the source until it is rewritten.
    store = store_of(server, collection)
    live = publish(store, **{"a.txt": 1})
    _, source, sha256 = backed_up(store, tmp_path / "a.snapshot")
    server.delete_collection(live)

    def killed(*args: object, **kwargs: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(vectorstore, "_metadata", killed)
    with pytest.raises(KeyboardInterrupt):
        vectorstore.restore(store, tmp_path / "a.snapshot", source, sha256=sha256)
    monkeypatch.undo()
    (orphan,) = generations_of(server, collection)
    assert recover(store) == [orphan]


def test_the_commands_back_up_lose_and_restore_an_index(
    server: QdrantClient,
    collection: str,
    make_config: MakeConfig,
    sample_corpus: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The drill, on a small corpus, through the commands themselves, with a complete generation
    # newer than the live one about, as this host had: it must not cost the real one.
    assert QDRANT_TEST_URL is not None
    monkeypatch.setenv("RAG_QDRANT_URL", QDRANT_TEST_URL)
    monkeypatch.setenv("RAG_QDRANT_COLLECTION", collection)
    monkeypatch.setenv("RAG_DATA_PATH", str(sample_corpus))
    config = str(make_config(use_fakes))
    folder = Path(config).parent / "backups" / collection
    store = store_of(server, collection)

    def live() -> str:
        found = live_index(store)
        assert isinstance(found, tuple)
        return found[0]

    assert ingest.main(["--config", config]) == 0
    original = live()
    before = points_of(server, original)
    (sample_corpus / "fake.txt").write_text("Published over the live alias.")
    assert ingest.main(["--config", config]) == 0
    vectorstore._switch(store, original)

    assert backup.main(["--config", config, "create"]) == 0
    (path,) = folder.glob("*.snapshot")
    assert backup.main(["--config", config, "restore", str(path), "--dry-run"]) == 0
    assert len(generations_of(server, collection)) == 2
    assert backup.main(["--config", config, "restore", str(path)]) == 0
    first = live()
    assert generations_of(server, collection) == [original, first]

    server.delete_collection(first)
    assert backup.main(["--config", config, "create"]) == 2  # nothing is live
    assert newest_complete(store) == original
    assert backup.main(["--config", config, "restore", str(path)]) == 0
    assert generations_of(server, collection) == [original, live()]
    assert points_of(server, live()) == before
    assert server.list_snapshots(original) == server.list_snapshots(live()) == []


def test_a_snapshot_short_of_a_point_publishes_nothing(
    server: QdrantClient, collection: str, tmp_path: Path
) -> None:
    # The manifest and the checksum both match: only the count shows it.
    store = store_of(server, collection)
    live = publish(store, **{"a.txt": 3})
    server.delete(live, points_selector=[chunk_id("a.txt", "a" * 64, 0)], wait=True)
    _, source, sha256 = backed_up(store, tmp_path / "a.snapshot")
    with pytest.raises(StoreError, match="holds 2 chunks, but its manifest lists 3"):
        vectorstore.restore(store, tmp_path / "a.snapshot", source, sha256=sha256)
    assert store.alias_target() == live


def test_with_no_alias_a_restore_still_sorts_after_every_generation(
    server: QdrantClient, collection: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A clock that stepped back, and no live generation to name the new one after: sorted
    # before the survivor, the restored one would leave it to be deleted as a newer orphan.
    store = store_of(server, collection)
    with monkeypatch.context() as patched:
        patched.setattr(vectorstore, "_next_stamp", lambda store, live: "29991231T235959000000Z")
        survivor = publish(store, **{"a.txt": 1})
    _, source, sha256 = backed_up(store, tmp_path / "a.snapshot")
    server.update_collection_aliases(
        change_aliases_operations=[
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=collection))
        ]
    )
    restored = vectorstore.restore(store, tmp_path / "a.snapshot", source, sha256=sha256).generation
    assert restored > survivor
    assert recover(store) == []
