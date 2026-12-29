"""Loading real files: the actionable-error contract (FR-8) and path anchoring (NFR-11)."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import REAL_CONFIG, REPO_ROOT, MakeConfig

from rag_qa.config import ConfigError, check_imports, load_config, merge_overlay
from rag_qa.schema import RagConfig
from rag_qa.settings import (
    ENV_CONFIG_OVERLAY,
    ENV_STATE_PATH,
    ENV_VECTOR_STORE_PATH,
    FallbackSettings,
)

#: The compose stack's overlay, committed beside config.yaml (S3-9).
DOCKER_OVERLAY = REPO_ROOT / "config.docker.yaml"


def test_real_config_loads_and_every_reference_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_STATE_PATH)  # the suite points it at each test's own folder
    config = load_config(REAL_CONFIG)

    assert isinstance(config, RagConfig)
    assert config.paths.data == REPO_ROOT / "corpus"
    assert config.paths.state == REPO_ROOT / "var"
    assert config.paths.backups == REPO_ROOT / "backups"
    ingestion, query = config.pipeline.ingestion, config.pipeline.query
    for ref in (ingestion.splitter, ingestion.embedder, query.llm, config.pipeline.vector_store):
        assert config.component(ref).target
    assert config.retriever(query.retriever).kwargs()
    # S3-4: SRS §7.1's declared limit, above the largest corpus file (25.4 MB); and no
    # per-extension splitter, so every file is chunked as before.
    assert ingestion.max_file_mb == 50
    assert ingestion.splitters == {}


def test_without_the_s3_4_keys_there_is_no_limit_and_one_splitter(make_config: MakeConfig) -> None:
    def older(c: dict[str, Any]) -> None:
        c["pipeline"]["ingestion"].pop("splitters")
        c["pipeline"]["ingestion"].pop("max_file_mb")

    ingestion = load_config(make_config(older)).pipeline.ingestion
    assert (ingestion.splitters, ingestion.max_file_mb) == ({}, None)
    assert ingestion.splitter_for(".md") == ingestion.splitter


def test_a_per_extension_splitter_is_a_checked_reference(make_config: MakeConfig) -> None:
    def markdown(c: dict[str, Any]) -> None:
        c["pipeline"]["ingestion"]["splitters"] = {".md": "components.splitters.markdown"}

    config = load_config(make_config(markdown))
    ingestion = config.pipeline.ingestion
    assert ingestion.splitter_for(".md") == "components.splitters.markdown"
    assert ingestion.splitter_for(".pdf") == ingestion.splitter
    # Listed with every other reference in use, so a check of them all imports it too.
    references = config.references()
    assert references["pipeline.ingestion.splitters['.md']"] == "components.splitters.markdown"
    check_imports(config, ["components.splitters.markdown"])  # MarkdownTextSplitter is there


# --- malformed configs: each one a small edit of the real file ----------------------


def _rename(section: dict[str, Any], old: str, new: str) -> None:
    section[new] = section.pop(old)


MALFORMED = [
    pytest.param(
        lambda c: _rename(c["components"], "llms", "llmS"),
        ["components:", "unknown key 'llmS'", "did you mean 'llms'"],
        id="ISS-01 component-kind typo",
    ),
    pytest.param(
        lambda c: c["pipeline"]["query"].update(llm="components.llms.mistral_olama"),
        ["pipeline.query.llm", "no entry 'mistral_olama'", "did you mean 'mistral_ollama'"],
        id="entry-name typo",
    ),
    pytest.param(
        lambda c: c["pipeline"]["query"].update(retriever="components.llms.mistral_ollama"),
        ["pipeline.query.retriever", "points into components.llms", "components.retrievers"],
        id="reference to the wrong kind",
    ),
    pytest.param(
        lambda c: c["pipeline"]["query"].update(llm="mistral"),
        ["pipeline.query.llm", "not a component reference", "components.llms.<name>"],
        id="bare name instead of a reference",
    ),
    pytest.param(
        lambda c: c["paths"].update(data="/home/someone-else/corpus"),
        ["paths:", "absolute path", "relative to the config file", "RAG_DATA_PATH"],
        id="ISS-02 absolute path",
    ),
    pytest.param(
        lambda c: c["paths"].update(data="~/corpus"),
        ["paths:", "absolute path", "RAG_DATA_PATH"],
        id="home-relative path",
    ),
    pytest.param(
        lambda c: c["paths"].update(data=None),
        ["paths:", "'data' is empty", "RAG_DATA_PATH"],
        id="empty path",
    ),
    # --- the store (S3-2, DEC-19) ---
    pytest.param(
        lambda c: c["paths"].update(vector_store="vectorstore/db_faiss"),
        ["paths:", "'vector_store' was removed in 1.0", "docker compose up -d qdrant"],
        id="v0.3's paths.vector_store",
    ),
    pytest.param(
        lambda c: c["pipeline"].pop("vector_store"),
        ["pipeline.vector_store: required key is missing"],
        id="no store in the pipeline",
    ),
    pytest.param(
        lambda c: c["pipeline"].update(vector_store="components.llms.mistral_ollama"),
        ["pipeline.vector_store", "points into components.llms", "components.vector_stores"],
        id="store reference to the wrong kind",
    ),
    pytest.param(
        lambda c: c["components"]["vector_stores"]["qdrant"].update(_target_="x.FAISS"),
        ["components.vector_stores.qdrant", "outside the import allowlist"],
        id="a store outside the allowlist",
    ),
    pytest.param(
        lambda c: c["components"]["vector_stores"]["qdrant"].update(collection="Rag-QA"),
        ["vector_stores.qdrant: collection 'Rag-QA' must be 1 to 48 lowercase"],
        id="a collection name with a hyphen",
    ),
    pytest.param(
        lambda c: c["components"]["retrievers"]["vector_search"].update(search_type="mmr"),
        ["search_type 'mmr' is not supported", "similarity only"],
        id="a search the store does not run",
    ),
    pytest.param(
        lambda c: c.update(vector_store_path="vectorstore/db_faiss"),
        ["unknown key 'vector_store_path'"],
        id="ISS-11 duplicated top-level path key",
    ),
    pytest.param(
        lambda c: c["pipeline"]["query"].pop("prompt"),
        ["pipeline.query.prompt: required key is missing"],
        id="missing required section",
    ),
    pytest.param(
        lambda c: c["components"]["llms"]["mistral_ollama"].pop("_target_"),
        ["components.llms.mistral_ollama._target_: required key is missing"],
        id="component without _target_",
    ),
    pytest.param(
        lambda c: _rename(
            c["components"]["retrievers"]["vector_search"], "search_kwargs", "serch_kwargs"
        ),
        ["unknown key 'serch_kwargs'", "did you mean 'search_kwargs'"],
        id="retriever option typo",
    ),
    # --- the S1-3 loader map ---
    pytest.param(
        lambda c: c["components"]["loaders"]["pdf"].update(extensions=[".pdf"]),
        ["components:", "'extensions' moved", "pipeline.ingestion.loaders"],
        id="pre-S1-3 extensions key left in a loader",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"]["loaders"].update({"PDF": "components.loaders.pdf"}),
        ["pipeline.ingestion:", "'PDF'", "can never match", "lowercase"],
        id="extension key without its dot",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"]["loaders"].update({".Md": "components.loaders.txt"}),
        ["'.Md'", "can never match"],
        id="uppercase extension key",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"]["loaders"].update(
            {".tar.gz": "components.loaders.txt"}
        ),
        ["'.tar.gz'", "can never match", "one leading dot"],
        id="two-dot extension key (Path.suffix is only .gz)",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"]["loaders"].update({".pdf": "components.loaders.pfd"}),
        ["pipeline.ingestion.loaders['.pdf']", "no entry 'pfd'", "did you mean 'pdf'"],
        id="loader reference typo",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"]["loaders"].update(
            {".pdf": "components.llms.mistral_ollama"}
        ),
        ["pipeline.ingestion.loaders['.pdf']", "points into components.llms", "components.loaders"],
        id="loader map pointing at the wrong kind",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"].pop("loaders"),
        ["pipeline.ingestion.loaders: required key is missing"],
        id="no loader map",
    ),
    # --- S3-4: per-extension splitters and a maximum file size ---
    pytest.param(
        lambda c: c["pipeline"]["ingestion"]["splitters"].update(
            {"md": "components.splitters.markdown"}
        ),
        ["pipeline.ingestion:", "splitters: extension keys 'md'", "can never match"],
        id="splitter extension key without its dot",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"]["splitters"].update(
            {".rst": "components.splitters.markdown"}
        ),
        ["splitters: '.rst' has no loader", "pipeline.ingestion.loaders", "never be used"],
        id="a splitter for an extension no loader reads",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"]["splitters"].update(
            {".md": "components.splitters.markdwn"}
        ),
        ["pipeline.ingestion.splitters['.md']", "no entry 'markdwn'", "did you mean 'markdown'"],
        id="splitter reference typo",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"]["splitters"].update({".md": "components.loaders.txt"}),
        [
            "pipeline.ingestion.splitters['.md']",
            "points into components.loaders",
            "components.splitters",
        ],
        id="splitter map pointing at the wrong kind",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"].update(max_file_mb=0),
        ["pipeline.ingestion.max_file_mb", "greater than 0"],
        id="a zero file size limit",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"].update(max_file_mb=-5),
        ["pipeline.ingestion.max_file_mb", "greater than 0"],
        id="a negative file size limit",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"].update(max_file_mb=True),
        ["pipeline.ingestion.max_file_mb", "valid number"],
        id="a boolean file size limit (not read as 1)",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"].update(max_file_mb="50"),
        ["pipeline.ingestion.max_file_mb", "valid number"],
        id="a quoted file size limit",
    ),
    pytest.param(
        lambda c: c["pipeline"]["ingestion"].update(max_file_mb=float("inf")),
        ["pipeline.ingestion.max_file_mb", "finite number"],
        id="an infinite file size limit",
    ),
]


@pytest.mark.parametrize(("edit", "expected"), MALFORMED)
def test_malformed_config_fails_with_an_actionable_error(
    make_config: MakeConfig, edit: Any, expected: list[str]
) -> None:
    path = make_config(edit)
    with pytest.raises(ConfigError) as exc:
        load_config(path)

    message = str(exc.value)
    print(message)  # shown with -s: the evidence FR-8 asks for
    assert str(path.resolve()) in message
    for fragment in expected:
        assert fragment in message
    assert "validation error for" not in message  # never the raw Pydantic header


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("", "is empty", id="empty file"),
        pytest.param("# only a comment\n", "is empty", id="comments only"),
        pytest.param("components: [unclosed\n", "line 2", id="invalid YAML"),
        pytest.param("- a\n- b\n", "must be a mapping", id="top level is a list"),
    ],
)
def test_unreadable_config_fails_with_an_actionable_error(
    make_config: MakeConfig, text: str, expected: str
) -> None:
    path = make_config(text=text)
    with pytest.raises(ConfigError) as exc:
        load_config(path)
    print(exc.value)
    assert str(path.resolve()) in str(exc.value)
    assert expected in str(exc.value)


def test_missing_config_file_fails_with_an_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Config file not found.*RAG_CONFIG"):
        load_config(tmp_path / "nope.yaml")


def test_config_error_does_not_chain_the_pydantic_dump(make_config: MakeConfig) -> None:
    path = make_config(lambda c: _rename(c["components"], "llms", "llmS"))
    with pytest.raises(ConfigError) as exc:
        load_config(path)
    assert exc.value.__cause__ is None
    assert exc.value.__suppress_context__


# --- path anchoring: the S0-4 semantics, unchanged -----------------------------------


@pytest.fixture
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A working directory that is not the config file's directory."""
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


def test_relative_path_in_the_file_anchors_to_the_config_dir(
    make_config: MakeConfig, elsewhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_STATE_PATH)
    path = make_config()
    config = load_config(path)
    assert config.paths.data == (path.parent / "corpus").resolve()
    assert config.paths.state == (path.parent / "var").resolve()


def test_relative_env_override_anchors_to_the_working_dir(
    make_config: MakeConfig, elsewhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_DATA_PATH", "./mydocs")
    config = load_config(make_config())
    assert config.paths.data == (elsewhere / "mydocs").resolve()


def test_absolute_env_override_is_accepted(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = (tmp_path / "machine-specific" / "var").resolve()
    monkeypatch.setenv(ENV_STATE_PATH, str(target))
    assert load_config(make_config()).paths.state == target


def test_rag_backup_path_overrides_where_the_backups_go(
    make_config: MakeConfig, elsewhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_config()
    assert load_config(path).paths.backups == (path.parent / "backups").resolve()
    monkeypatch.setenv("RAG_BACKUP_PATH", "./copies")
    assert load_config(path).paths.backups == (elsewhere / "copies").resolve()


def test_a_state_path_is_resolved_through_links_as_data_is(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # v0.3 kept the store path's last part unresolved, since it was the link to the live
    # generation (DEC-17). paths.state is a plain folder: the link is followed before ".."
    # applies, exactly as resolve() always did.
    (tmp_path / "deep" / "real").mkdir(parents=True)
    (tmp_path / "linked").symlink_to(tmp_path / "deep" / "real")
    monkeypatch.setenv(ENV_STATE_PATH, str(tmp_path / "linked" / ".." / "var"))
    assert load_config(make_config()).paths.state == tmp_path / "deep" / "var"


def test_rag_vector_store_path_is_refused_while_set(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Never ignored (DEC-19): caveat 9's scratch ingest set it to stay off the real index,
    # and ignored, it would write the real index. Refused before the file is even read.
    monkeypatch.setenv(ENV_VECTOR_STORE_PATH, str(tmp_path / "index"))
    with pytest.raises(ConfigError) as exc:
        load_config(tmp_path / "no-such-config.yaml")
    message = str(exc.value)
    assert "RAG_VECTOR_STORE_PATH is set" in message
    assert "RAG_QDRANT_COLLECTION" in message  # the migration
    monkeypatch.setenv(ENV_VECTOR_STORE_PATH, "")  # empty counts as unset, as for every path
    assert isinstance(load_config(make_config()), RagConfig)


@pytest.mark.parametrize("name", ["Rag-QA", "rag--gen-x", "a" * 49, "has space"])
def test_a_bad_collection_in_the_environment_is_refused_at_load(
    make_config: MakeConfig, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("RAG_QDRANT_COLLECTION", name)
    with pytest.raises(ConfigError) as exc:
        load_config(make_config())
    assert "RAG_QDRANT_COLLECTION: collection" in str(exc.value)
    assert "1 to 48 lowercase letters" in str(exc.value)


def test_absolute_path_in_the_file_is_fine_when_the_env_overrides_it(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The env wins, so the file's value is never used and is not an error.
    monkeypatch.setenv("RAG_DATA_PATH", str(tmp_path))
    path = make_config(lambda c: c["paths"].update(data="/home/someone-else/corpus"))
    assert load_config(path).paths.data == tmp_path.resolve()


def test_empty_env_override_counts_as_unset(
    make_config: MakeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_DATA_PATH", "")
    path = make_config()
    assert load_config(path).paths.data == (path.parent / "corpus").resolve()


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda c: c.pop("paths"), id="no paths section"),
        pytest.param(lambda c: c.update(paths=None), id="empty paths section"),
    ],
)
def test_omitted_paths_fall_back_to_anchored_defaults(
    make_config: MakeConfig, edit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_STATE_PATH)
    path = make_config(edit)
    config = load_config(path)
    assert config.paths.data == (path.parent / "corpus").resolve()
    assert config.paths.state == (path.parent / "var").resolve()


def test_rag_config_selects_the_file(
    make_config: MakeConfig, elsewhere: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_config()
    monkeypatch.setenv("RAG_CONFIG", str(path))
    assert load_config().paths.data == (path.parent / "corpus").resolve()


def test_explicit_path_beats_rag_config(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_CONFIG", str(tmp_path / "does-not-exist.yaml"))
    assert load_config(REAL_CONFIG).paths.data == REPO_ROOT / "corpus"


def test_unrelated_rag_variables_are_ignored(
    make_config: MakeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # e.g. a leftover RAG_EMBED_DEVICE from the dropped device-setting idea (DEC-10)
    monkeypatch.setenv("RAG_EMBED_DEVICE", "cuda")
    assert isinstance(load_config(make_config()), RagConfig)


def test_trust_remote_code_in_the_config_file_is_a_load_error_naming_where(
    make_config: MakeConfig,
) -> None:
    # S2-7 (DEC-18): the real embedder entry, given someone else's code to trust.
    def edit(c: dict[str, Any]) -> None:
        c["components"]["embedders"]["minilm_cpu"]["model_kwargs"]["trust_remote_code"] = True

    with pytest.raises(ConfigError) as exc:
        load_config(make_config(edit))
    assert "components: embedders.minilm_cpu.model_kwargs.trust_remote_code" in str(exc.value)


# --- the hosted fallback and its key (S3-6, DEC-21) -----------------------------------------


def test_the_committed_config_names_no_fallback_and_loads_with_its_own() -> None:
    assert load_config(REAL_CONFIG).pipeline.query.fallback_llm is None


def test_the_committed_fallback_entry_passes_its_rules_once_set(make_config: MakeConfig) -> None:
    # The real check's scratch config: the committed entry, referenced (D8 of S3-6's plan).
    path = make_config(
        lambda c: c["pipeline"]["query"].update(fallback_llm="components.llms.groq_fallback")
    )
    spec = load_config(path).component("components.llms.groq_fallback").spec()
    assert spec["base_url"] == "https://api.groq.com/openai/v1"
    assert spec["max_retries"] == 0


def test_an_api_key_in_an_llm_entry_is_refused_at_load_without_its_value(
    make_config: MakeConfig,
) -> None:
    path = make_config(
        lambda c: c["components"]["llms"]["groq_fallback"].update(api_key="gsk-sentinel")
    )
    with pytest.raises(ConfigError) as exc:
        load_config(path)
    assert "llms.groq_fallback.api_key: a credential in a config file" in str(exc.value)
    assert "gsk-sentinel" not in str(exc.value)


def test_the_fallback_s_key_is_read_from_the_environment_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert FallbackSettings().api_key is None
    monkeypatch.setenv("RAG_FALLBACK_API_KEY", "")
    assert FallbackSettings().api_key is None  # empty counts as unset, as every RAG_* does
    monkeypatch.setenv("RAG_FALLBACK_API_KEY", "gsk-sentinel")
    settings = FallbackSettings()
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "gsk-sentinel"
    assert "gsk-sentinel" not in repr(settings) and "gsk-sentinel" not in str(settings)


@pytest.mark.parametrize("key", ["s3ntinel ", " s3ntinel", "s3ntinel\n", "s3nti nel", "s3ntinél"])
def test_a_qdrant_key_no_header_can_carry_is_refused_and_never_repeated(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Sent, it came back whole in the HTTP client's error, "Illegal header value b'…'", on the
    # terminal and in the container's log (S3-9's second review).
    monkeypatch.setenv("RAG_QDRANT_API_KEY", key)
    with pytest.raises(ConfigError) as exc:
        load_config(REAL_CONFIG)
    assert "RAG_QDRANT_API_KEY: must be visible ASCII characters with no spaces" in str(exc.value)
    assert "s3nti" not in str(exc.value)


# --- an overlay merged over the config (S3-9, SRS §8.3, DEC-24) ------------------------------


def write_overlay(path: Path, overlay: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(overlay, sort_keys=False))
    return path


def test_mappings_merge_at_every_depth_and_lists_and_scalars_replace() -> None:
    base = {"a": {"b": {"c": 1, "d": [1, 2]}, "e": "kept"}, "f": [1]}
    overlay = {"a": {"b": {"c": 2, "d": [3], "new": True}}, "f": None}
    merged = merge_overlay(base, overlay)
    assert merged == {"a": {"b": {"c": 2, "d": [3], "new": True}, "e": "kept"}, "f": None}
    # neither input changed: the base's own dicts are copied where a merge goes through them
    assert base == {"a": {"b": {"c": 1, "d": [1, 2]}, "e": "kept"}, "f": [1]}
    assert overlay == {"a": {"b": {"c": 2, "d": [3], "new": True}}, "f": None}


def test_a_mapping_set_over_a_scalar_replaces_it_and_the_reverse() -> None:
    assert merge_overlay({"a": 1}, {"a": {"b": 2}}) == {"a": {"b": 2}}
    assert merge_overlay({"a": {"b": 2}}, {"a": 1}) == {"a": 1}


def test_an_overlay_named_in_the_environment_is_merged_before_validation(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def a_list(c: dict[str, Any]) -> None:
        c["components"]["splitters"]["english_recursive"]["separators"] = ["\n\n", "\n", " "]

    path = make_config(a_list)
    overlay = {
        "components": {
            "llms": {"mistral_ollama": {"base_url": "http://gpu-box:11434"}},
            "splitters": {"english_recursive": {"separators": ["."]}},
        },
        "pipeline": {"query": {"reranker": None, "reranker_candidates": None}},
    }
    monkeypatch.setenv(ENV_CONFIG_OVERLAY, str(write_overlay(tmp_path / "o" / "ov.yaml", overlay)))
    config = load_config(path)

    llm = config.component("components.llms.mistral_ollama").spec()
    assert llm["base_url"] == "http://gpu-box:11434"
    assert (llm["model"], llm["num_ctx"]) == ("mistral", 4096)  # the base's keys stay
    splitter = config.component("components.splitters.english_recursive").spec()
    assert splitter["separators"] == ["."]  # replaced, never appended to
    assert splitter["chunk_size"] == 1000
    assert config.pipeline.query.reranker is None  # null replaces too
    assert config.pipeline.query.reranker_candidates is None


def test_nothing_is_merged_unless_the_environment_names_an_overlay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # config.docker.yaml sits beside config.yaml, and is never picked up by being there.
    assert (
        "base_url"
        not in load_config(REAL_CONFIG).component("components.llms.mistral_ollama").spec()
    )
    monkeypatch.setenv(ENV_CONFIG_OVERLAY, "")  # empty counts as unset, as every RAG_* does
    assert (
        "base_url"
        not in load_config(REAL_CONFIG).component("components.llms.mistral_ollama").spec()
    )


def test_the_overlay_s_paths_anchor_to_the_config_file_s_folder(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_STATE_PATH)
    path = make_config()
    overlay = write_overlay(tmp_path / "deploy" / "ov.yaml", {"paths": {"data": "docs2"}})
    monkeypatch.setenv(ENV_CONFIG_OVERLAY, str(overlay))
    paths = load_config(path).paths
    assert paths.data == (path.parent / "docs2").resolve()  # not the overlay's own folder
    assert paths.state == (path.parent / "var").resolve()


def test_a_relative_overlay_path_is_the_working_directory_s(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_config()
    cwd = tmp_path / "elsewhere"
    write_overlay(
        cwd / "ov.yaml", {"components": {"vector_stores": {"qdrant": {"url": "http://q:6333"}}}}
    )
    monkeypatch.chdir(cwd)
    monkeypatch.setenv(ENV_CONFIG_OVERLAY, "ov.yaml")
    assert (
        load_config(path).component("components.vector_stores.qdrant").spec()["url"]
        == "http://q:6333"
    )


def test_the_overlay_meets_every_rule_the_config_does(
    make_config: MakeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A typo, code from a model's repository and an absolute path: each refused, as in the
    # config file itself, and the message names both files.
    path = make_config()
    overlay = tmp_path / "ov.yaml"
    monkeypatch.setenv(ENV_CONFIG_OVERLAY, str(overlay))
    remote_code = {"embedders": {"minilm_cpu": {"model_kwargs": {"trust_remote_code": True}}}}
    for merged, expected in [
        ({"pipline": {}}, "unknown key 'pipline' (did you mean 'pipeline'?)"),
        ({"components": remote_code}, "trust_remote_code is set"),
        ({"paths": {"data": "/home/someone-else/corpus"}}, "'data' is an absolute path"),
    ]:
        write_overlay(overlay, merged)
        with pytest.raises(ConfigError) as exc:
            load_config(path)
        message = str(exc.value)
        print(message)
        assert f"Invalid config: {path.resolve()}, with {overlay.resolve()} over it" in message
        assert expected in message


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(None, "Config overlay not found", id="missing"),
        pytest.param("", "is empty. Give it the keys to change", id="empty"),
        pytest.param("# only a comment\n", "is empty", id="comments only"),
        pytest.param("components: [unclosed\n", "is not valid YAML", id="invalid YAML"),
        pytest.param("- a\n", "must be a mapping of the keys to change, got a list", id="a list"),
    ],
)
def test_an_overlay_that_cannot_be_used_is_an_actionable_error(
    make_config: MakeConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str | None,
    expected: str,
) -> None:
    overlay = tmp_path / "ov.yaml"
    if text is not None:
        overlay.write_text(text)
    monkeypatch.setenv(ENV_CONFIG_OVERLAY, str(overlay))
    with pytest.raises(ConfigError) as exc:
        load_config(make_config())
    print(exc.value)
    assert str(overlay) in str(exc.value)
    assert expected in str(exc.value)
    if text is None:
        assert "RAG_CONFIG_OVERLAY" in str(exc.value)


def test_the_docker_overlay_moves_the_models_and_the_store_onto_the_stack_s_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = load_config(REAL_CONFIG)
    monkeypatch.setenv(ENV_CONFIG_OVERLAY, str(DOCKER_OVERLAY))
    stacked = load_config(REAL_CONFIG)
    for name in ("mistral_ollama", "phi3_ollama", "qwen2_ollama"):
        ref = f"components.llms.{name}"
        assert stacked.component(ref).spec() == {
            **base.component(ref).spec(),
            "base_url": "http://ollama:11434",
        }
    store = "components.vector_stores.qdrant"
    assert stacked.component(store).spec() == {
        **base.component(store).spec(),
        "url": "http://qdrant:6333",
    }
    # Nothing else moved: the merged config, those four keys aside, is the base.
    assert stacked.model_dump(exclude={"components": {"llms", "vector_stores"}}) == base.model_dump(
        exclude={"components": {"llms", "vector_stores"}}
    )
    assert (
        stacked.component("components.llms.groq_fallback").spec()
        == base.component("components.llms.groq_fallback").spec()
    )
