"""Tier 2's first half: answer every golden question as users get it (``rag-eval generate``).

Each question goes through :func:`rag_qa.answering.stream_answer`, the stream the CLI
and the API render (DEC-14), so tier 2 measures exactly what users get. The run records,
per question, the answer, the chunks the prompt got (``contexts``, which RAGAs judges
against), the sources as the stream reported them, the time to the first token and
to the end, the provider's token counts (S3-7) and the digest of the context the prompt was
rendered with (S3-11), which ``check --with-index`` compares. It also records the four
generation parts of the fingerprint (:mod:`.fingerprint`), and the generator's Ollama digest
and Qdrant's version, which are recorded, never hashed.
``rag-eval score`` then needs only this file, so scoring can run on Colab (DEC-15).

**The index must match the corpus and config the run records.** The fingerprint is
computed from the checkout, but the answers come from the index. An index not rebuilt
since a corpus edit would answer from old chunks under a fingerprint that claims the new
ones, and ``check`` would pass it (maintainer, 2026-10-06). So the run refuses an index
whose manifest disagrees with the same corpus scan the fingerprint hashes. The retrieval
half resolves the alias before each question (DEC-19), so a run outlives the ingests made
during it; a generation it moves to is held to the same scan first, and one that does not
match stops the run, resumable once the index matches again.
"""

import dataclasses
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from rag_qa.answering import Done, Sources, Token, stream_answer
from rag_qa.chain import QueryPipeline, RetrievalQuery, build_query_pipeline, check_index
from rag_qa.components import build_store, configured_sparse
from rag_qa.evaluation.checkpoint import Checkpoint, CheckpointError
from rag_qa.evaluation.dataset import GoldenItem
from rag_qa.evaluation.fingerprint import GENERATION_PARTS, corpus_part, corpus_scan, fingerprint
from rag_qa.evaluation.gate import (
    AnswerItem,
    AnswersRun,
    Generator,
    OllamaError,
    ollama_digests,
    ollama_root,
    ollama_tag,
)
from rag_qa.evaluation.retrieval import context_digest
from rag_qa.ingest import CorpusScan
from rag_qa.manifest import CHUNKING_VERSION, Manifest, diff, same_sparse
from rag_qa.schema import RagConfig
from rag_qa.vectorstore import server_version

#: The ``_target_`` whose model is an Ollama tag, so has a digest to record.
OLLAMA_CHAT = "langchain_ollama.ChatOllama"


class StaleIndexError(Exception):
    """The index is not what the corpus and config would build now: re-run ``rag-ingest``."""


def check_index_current(
    config: RagConfig, scan: CorpusScan, manifest: Manifest | None = None
) -> None:
    """Refuse an index that lags the corpus or the config (module docstring).

    Raises :class:`~rag_qa.chain.NoIndexError` or its subclass first, as every front end
    does; then :class:`StaleIndexError` when the manifest's documents (their bytes, loader
    or splitter, :func:`~rag_qa.manifest.diff`), chunking version or sparse record (S3-5)
    differ from what ``rag-ingest`` would build now. The manifest's top-level splitter
    decides nothing, as in ``rag-ingest`` (S3-4). The embedder's identity is
    :func:`~rag_qa.chain.check_index`'s own check. Reads the live generation's metadata
    only, or nothing when given its ``manifest``.
    """
    if manifest is None:
        _, manifest = check_index(config)
    changes = diff(manifest, {file.name: file.state for file in scan.files})
    problems = []
    counts = [
        f"{len(names)} {what}"
        for names, what in (
            (changes.added, "added"),
            (changes.changed, "changed"),
            (changes.removed, "removed"),
        )
        if names
    ]
    if counts:
        named = [*changes.added, *changes.changed, *changes.removed][:3]
        problems.append(f"documents {', '.join(counts)} (e.g. {', '.join(named)})")
    if manifest.chunking != CHUNKING_VERSION:
        problems.append(f"it was chunked by version {manifest.chunking}, not {CHUNKING_VERSION}")
    if not same_sparse(manifest.sparse, configured_sparse(config)):
        # rag-ingest would rebuild it (S3-5): its sparse vectors are not the config's.
        problems.append("its sparse vectors are not the configured sparse encoder's")
    if problems:
        raise StaleIndexError(
            f"the index is not up to date with the corpus and config: {'; '.join(problems)}. "
            f"Run rag-ingest first, so the answers come from the corpus this run records."
        )


def generator_record(config: RagConfig) -> Generator:
    """The model that answers, with its Ollama digest when it is an Ollama model.

    The digest is ``None`` when Ollama cannot say; ``check --with-ollama`` then reports
    that the run recorded none, rather than this run failing for want of a record.
    """
    ref = config.pipeline.query.llm
    spec = config.component(ref).spec()
    model = spec.get("model")
    if spec["_target_"] != OLLAMA_CHAT or not isinstance(model, str):
        return Generator(ref=ref, model=None, digest=None)
    try:
        digest = ollama_digests(ollama_root(spec.get("base_url"))).get(ollama_tag(model))
    except OllamaError:
        digest = None
    return Generator(ref=ref, model=model, digest=digest)


def qdrant_version(config: RagConfig) -> str:
    """The version of the server retrieval runs in: IDF and RRF are computed there (DEC-26)."""
    store = build_store(config)
    try:
        return server_version(store)
    finally:
        store.close()


def _recording(pipeline: QueryPipeline, captured: list[Document]) -> QueryPipeline:
    """``pipeline`` whose retrieval also keeps what it returned in ``captured``: exactly
    the chunks the prompt is rendered over, in the order it numbers them."""
    inner = pipeline.retrieve
    if inner is None:  # build_query_pipeline(require_index=True) never leaves it unset
        raise ValueError("the pipeline has no retrieval half")

    async def retrieve(asked: RetrievalQuery) -> list[Document]:
        docs = await inner.ainvoke(asked)
        captured[:] = docs
        return docs

    return dataclasses.replace(pipeline, retrieve=RunnableLambda(retrieve))


async def answer(pipeline: QueryPipeline, item: GoldenItem) -> AnswerItem:
    """One golden question, answered through :func:`~rag_qa.answering.stream_answer`."""
    captured: list[Document] = []
    recording = _recording(pipeline, captured)
    text: list[str] = []
    sources: list[dict[str, object]] = []
    done = None
    async for event in stream_answer(recording, item.question):
        if isinstance(event, Sources):
            sources = [dataclasses.asdict(source) for source in event.sources]
        elif isinstance(event, Token):
            text.append(event.text)
        elif isinstance(event, Done):
            done = event
    if done is None:  # stream_answer always ends with Done unless it raised
        raise RuntimeError("the answer stream ended without its Done event")
    return AnswerItem(
        id=item.id,
        question=item.question,
        answerable=item.answerable,
        answer="".join(text),
        contexts=[doc.page_content for doc in captured],
        sources=sources,
        ttft_ms=done.ttft_ms,
        total_ms=done.total_ms,
        input_tokens=done.input_tokens,
        output_tokens=done.output_tokens,
        context_sha256=context_digest(captured),
    )


def prepare(config: RagConfig, golden: Sequence[GoldenItem]) -> dict[str, str]:
    """Everything a run can refuse before a model loads: the four generation parts, and
    an index that lags them. Raises ``FingerprintError``, ``NoIndexError`` (or its
    subclass) or :class:`StaleIndexError`."""
    return _prepare(config, golden)[0]


def _prepare(config: RagConfig, golden: Sequence[GoldenItem]) -> tuple[dict[str, str], CorpusScan]:
    """:func:`prepare`'s parts, and the corpus scan the index was checked against."""
    scan = corpus_scan(config)
    check_index_current(config, scan)
    parts = fingerprint(config, golden, parts=("query", "ingestion", "questions"))
    parts["corpus"] = corpus_part(scan)  # the scan the index was just checked against
    return {part: parts[part] for part in GENERATION_PARTS}, scan


async def generate(
    config: RagConfig,
    golden: Sequence[GoldenItem],
    *,
    limit: int | None = None,
    progress: Callable[[int, int, AnswerItem], None] | None = None,
    checkpoint: Path | None = None,
    note: Callable[[str], None] | None = None,
) -> AnswersRun:
    """Answer the golden set's first ``limit`` questions (all, by default).

    The fingerprint covers the whole golden set either way; ``check`` refuses a run that
    does not cover every question. ``progress`` is called after each answer, with its
    1-based number and the total.

    With a ``checkpoint`` path, each answer is also kept there as it is made, and the
    questions it already holds are not asked again (:mod:`.checkpoint`). It resumes only a
    run with the same generation parts, generator (digest included) and ``limit``;
    otherwise it raises :class:`~.checkpoint.CheckpointError`. ``note`` hears that a run
    resumed. Qdrant's version is not part of that identity, so a resumed run records the
    last session's; each answer's context digest is its own.
    """
    parts, scan = _prepare(config, golden)
    generator = generator_record(config)
    qdrant = qdrant_version(config)
    items = list(golden if limit is None else golden[:limit])
    generated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    store = None
    done: dict[str, AnswerItem] = {}
    if checkpoint is not None:
        if checkpoint.exists() and generator.model is not None and generator.digest is None:
            # The run recorded one, so the identity would differ; that is no reason to
            # tell anyone to delete hours of answers (S2-5b's review).
            raise CheckpointError(
                f"cannot resume {checkpoint} yet: Ollama did not report {generator.model}'s "
                f"digest, which the run recorded. Check that Ollama is up, then run the same "
                f"command again"
            )
        store = Checkpoint(
            checkpoint,
            "answers",
            {
                "fingerprint": parts,
                "generator": generator.model_dump(),
                "limit": limit,
            },
        )
        resumed = store.load()
        if resumed is not None:
            generated_at = resumed.started_at
            done = {
                answered.id: answered
                for answered in (store.restore(AnswerItem, r) for r in resumed.records)
            }
            if note is not None:
                kept = sum(item.id in done for item in items)
                note(f"Resuming {checkpoint}: {kept} of {len(items)} already answered")
    answers = []
    pipeline = None  # built at the first question left to ask: none, if nothing is left
    try:
        for n, item in enumerate(items, 1):
            if item.id in done:
                answers.append(done[item.id])
                continue
            if pipeline is None:
                # A generation switched in mid-run must match the scan the run records.
                # No hosted fallback, ever (DEC-21): tier 2 measures the model it names.
                pipeline = build_query_pipeline(
                    config,
                    on_new_generation=lambda manifest: check_index_current(config, scan, manifest),
                    fallback=False,
                )
            answered = await answer(pipeline, item)
            if store is not None:
                store.append(answered.model_dump(mode="json"), started_at=generated_at)
            answers.append(answered)
            if progress is not None:
                progress(n, len(items), answered)
    finally:
        if pipeline is not None:
            await pipeline.aclose()
    return AnswersRun(
        generated_at=generated_at,
        limit=limit,
        fingerprint=parts,
        generator=generator,
        qdrant=qdrant,
        items=answers,
    )
