# S3-11: The tier-2 sweep: measure every lever on a T4

| | |
| --- | --- |
| **Status** | In progress. Plan approved 2026-12-30 (below, "The rules" and "Plan"), on Opus 5.6 |
| **Closes** | DEC-2 (the revisit: the choice); DEC-26 (the sweep, stages 1–4); backlog: the lenient judge (measured), the tier-2 follow-ups (measured), `rag-eval check` recomputing the aggregates, NFR-2a's missed target (the rerank's levers, chosen) |
| **Depends on** | S3-5 (the tier-1 tables), S3-10; the maintainer's hand labels |
| **Model** | fable (runs on Opus while Fable is unavailable; recorded under Deviation) |
| **Plan-first** | yes |
| **Branch** | `feat/s3-11-tier2-sweep`. Risky in cost rather than code: hours of GPU time, and the decisions that set v1.0's quality floors. |

## Goal

Every change in Phase 3 that moves a hashed input is measured here, and chosen (DEC-26). The
levers:

- the judge;
- the prompt (the refusal paraphrases, `glider-name`'s refusal, and LLM01's delimiting);
- hybrid retrieval with its sparse encoder;
- `min_score`;
- the PDF chunks' soft hyphens (moved from S3-11b, 2026-12-30);
- the rerank's cost, for NFR-2a (added at S3-7's close-out);
- the model (the DEC-2 revisit).

S3-11b commits the choices with the one re-run, and the committed run describes the system
that ships as v1.0.

**Split from the commit** (maintainer, design review 1), as S2-5 and S2-5b were. The sweep
spans several sessions of T4 time, and this story's pull request moves no hashed input, so
`main` stays fresh while it runs. Its runs are made from its branch. A prompt or
`format_docs` revision under test lives there, and lands only in S3-11b. Design:
ARCHITECTURE.md §3.1, DEC-26, DEC-27.

## Scope

**Before any run, the estimates** (CLAUDE.md: surface them first). About 5–9 h of T4 time
across 3–4 sessions, this story's and S3-11b's together (DEC-26, design review 2; the first
draft said 4–6 h). That is 5–7 scorings at 35–50 min, generations of about 15 min each, and
15–25 min of setup per session. Generation has not been timed on a T4, so stage 0's run
revises the estimate. S3-11b adds about 70 min of generation here.

**The rules are committed before stage 0 runs** (DEC-26, design review 2). Each stage's rule
below is a margin with a default, fixed in this file in a commit before the first run, never
read off the results. The golden set can show only large differences:

- 4 of the 20 faithfulness items are below 1 (0.0, 0.67, 0.75 and 0.75);
- context recall is 1.0 on all 20;
- a decline rate of 3 in 5 has a 95% interval of 0.23 to 0.88;
- a sign test needs 6 changed items, all one way, for p = 0.03.

**The stages, in order:**

- **Stage 0, the hardware** (no scoring; design review 2). Generate v0.3's exact
  configuration on the T4, and diff its 25 answers with the committed ones (about 15 min).
  It measures how far a T4 result carries to this CPU, and the record says so beside every
  choice below.
- **Stage 1, the judge** (no generation). The maintainer's `eval/hand_labels.jsonl` gives
  one line per answerable `id`: `faithful` (`yes`, `partly` or `no`), `unsupported` and
  `notes`. Commit it; tier 2 never reads it, so nothing hashed moves.
  - **Measure:** compute gemma2:9b's agreement from the committed v0.3 scores: mean absolute
    error against yes = 1, partly = 0.5, no = 0, and every answer labelled `no` that it
    scored faithful.
  - **If it fails** (any false "faithful", or an error over 0.15): score the v0.3 answers on
    the T4 with a stronger judge, `gemma3:12b` at 4 bits, through a candidate Modelfile,
    `eval/judge.<name>.Modelfile`. It is hashed only once the config names it, which S3-11b
    does if it wins.
  - **It will fail** (design review 2): S2-5b found two wrong answers it scored as faithful.
    So this scoring is certain, about 45–50 min.
  - **gemma3:12b fits a T4.** Its weights are 8.2 GB, and at 8k context its KV cache is
    about 0.8 GiB with its sliding window, or 3 GiB without, so it takes about 9.5–12 GB of
    the T4's 15. Run Ollama with `OLLAMA_NUM_PARALLEL=1`, and check the size with `ollama ps`
    before scoring.
  - **"Better," fixed in advance:** fewer `no`-labelled answers scored faithful (0.5 or
    more), then the lower mean absolute error. A tie keeps gemma2:9b. If both pass a wrong
    answer, keep the better one and record its leniency.
  - **Record both tables here.**
- **Stage 2, retrieval, fixed from tier 1** (S3-5's tables; no tier-2 sweep):
  - hybrid on or off;
  - `rrf_k` and the prefetch limit;
  - `min_score`;
  - **the rerank's cost, for NFR-2a** (maintainer, 2026-10-25, at S3-7's close-out):
    - **Why:** S3-7 measured the `sources` p95 at 2.09 s, then 2.02 s, against DEC-27 (a)'s
      under 2 s with the model idle. Nearly all of it is `ms-marco-MiniLM-L-6-v2` scoring
      20 candidates on the CPU; the search takes about 30 ms.
    - **The levers:** `reranker_candidates` below 20, and a smaller cross-encoder as a new
      reranker entry (`cross-encoder/ms-marco-MiniLM-L-4-v2`, say). Both move hashed
      inputs, so they ride S3-11b's one re-run.
    - **How:** each setting gets tier 1, and `scripts/bench_retrieval.py`'s NFR-2a timing on
      this CPU with the model idle: a few minutes each, no T4.
    - **The rule** is step 4 of stage 2 in "The rules". Its default here was the fastest setting
      that passes; the maintainer chose the smallest change that passes (2026-12-30). If none
      does, S3-12's amend session sets DEC-27 (a) from the measured p95.

  The choice is recorded here. The candidate runs use it through a scratch config, with a
  hybrid ingest on the T4 when hybrid is on; S3-11b sets it in `config.yaml`.
  - **On the chunks S3-11b ships** (caveat 37, added 2026-10-22). S3-5 measured with pypdf
    6.19.0, but S3-11b bumps it with `CHUNKING_VERSION` 2, which changed 7 of the 25 golden
    contexts. So S3-11 first repeats S3-5's dense-against-hybrid and `min_score` tables
    with the bump, and every candidate run uses those chunks. S3-5's `~/dev/rag-s3-5/run.sh` does
    not fit as it is: its dense runs read the live index, which holds 6.19.0's chunks. Copies of
    its scripts in `~/dev/rag-s3-11/` do.
- **Stage 3, the prompt**, with mistral, generated and scored on a Colab T4: v0.3's prompt
  against the revised one.
  - **The revision:**
    - a refusal instruction that keeps the decline marker's phrase, for the two refusals
      that paraphrased past it;
    - a look at `glider-name`'s refusal, whose title chunk was in context;
    - LLM01: each chunk delimited as data in `format_docs`, with a closing delimiter that a
      chunk cannot forge, and a system sentence that the documents are data, not
      instructions.
  - **The rule** (design review 2): keep the revision if all three hold:
    - the decline rate improves;
    - no answerable question newly declines;
    - no metric falls by more than 0.05 against the v0.3 prompt's own T4 run, scored by the
      same judge. The floors are not the bar here: they were set on CPU answers, scored by
      gemma2:9b.
- **Stage 4, the model** (DEC-2), with the chosen prompt and retrieval, on the T4.
  - **Candidates:** mistral and `qwen2.5:7b` (maintainer, 2026-12-30). The defaults also had phi3
    and `qwen2:7b`: phi3 stays the fallback it is, and `qwen2:7b` gives way to its successor.
  - **The choice** (design review 2): mistral stays unless a candidate leads by at least
    0.10 in faithfulness (2 of 20 items) or 0.2 in the decline rate (1 of 5), with no metric
    behind by more than 0.05. A tie goes to the time to first token on this CPU, from one
    timed question here.
  - The chosen model becomes `pipeline.query.llm` in S3-11b; the others stay as entries
    (keep the alternatives as config axes).
- **Colab generation** (the notebook from S2-5b, extended; DEC-26, design review 2):
  - Qdrant's static binary, started in the background;
  - the repository at this branch's commit, synced with a plain `uv sync`: CPU torch, since
    the T4 runs Ollama only;
  - this host's index, restored from a snapshot made here (`rag-backup create` here,
    `rag-backup restore` there), not ingested again with `minilm_cuda`. With hybrid on, the
    hybrid index is built here too;
  - queries embedded with `minilm_cpu`, and each question's context digest compared with
    this host's contexts file before anything is generated;
  - `rag-eval generate --out`, with Ollama 0.22.1 on the T4.

  Every candidate is generated there, so they share hardware. No CUDA torch is installed:
  S1-7's cu130 wheels need a recent NVIDIA driver, which no Colab run has shown yet (the
  backlog's CUDA 12 line), and GPU embeddings could move a near-tie in the contexts.
- **Code that the runs need, merged here.** It moves no hashed input.
  - **`rag-eval check` recomputes the aggregates** from the items, and refuses a file whose
    aggregates disagree (backlog; S2-5b's second review). A test edits an item and expects
    the refusal. The committed v0.3 run passes: S2-5b recomputed it exactly.
  - **The answers file records each question's context digest** (S3-2's `--contexts-out`),
    and the Qdrant server's version beside the generator's digest, recorded and not hashed:
    IDF and RRF run in the server (design review 1). `rag-eval check --with-index` compares
    the digests locally, as `--with-ollama` compares model digests. v0.3's answers file,
    which has neither, still loads.
- **Records:**
  - every stage's table goes here, with what it cost;
  - the choices for S3-11b: the judge, the prompt revision, the retrieval settings, the
    rerank's setting, and the model;
  - stage 2's `sources` p95 for each rerank setting tried (NFR-2a);
  - the T4's time to first token (DEC-27 b);
  - stage 0's count of answers that differ, and the context digests' comparison.

## The rules (fixed 2026-12-30, before any run)

These replace the defaults in "Scope" where the two differ. The commit that adds them comes before
stage 0 and stage 2. The maintainer decided the rerank's order and stage 4's one candidate.

- **Stage 0, the hardware.** It records how many of the 25 answers differ from the committed ones.
  It decides nothing, and is quoted beside every later choice.
- **Before any generation on Colab,** all 25 contexts match this host's file. If one differs, the
  session stops there and the file comes back here.
- **Stage 1, the judge.** Labels count as yes = 1, partly = 0.5 and no = 0. A *false faithful* is
  a `no` answer scored 0.5 or more.
  - Fewer false faithfuls wins, then the lower mean absolute error. A tie keeps gemma2:9b.
  - An unscored answer is left out of the error. A judge that leaves more than 2 of the 20
    unscored is out.
  - The labels are written before their author sees gemma3's scores.
- **Stage 2, retrieval,** on the chunks of pypdf 7.4.2, in this order:
  1. **Hybrid on** only if it wins more questions than it loses, loses no hit dense had, and its
     MRR is not lower (S3-5's rule). A win is a better first-hit rank.
  2. **Soft hyphens joined** in the PDF loader, with the whitespace after them, if no hit is lost
     and neither MRR nor recall falls. If they are joined, step 1 is checked again.
  3. **`rrf_k` 10, or `prefetch` 20,** only by step 1's rule against 60 and 40. `avg_len` stays
     100.76 unless the new chunks' mean differs from it by more than 5%.
  4. **The rerank, for NFR-2a.** 20 candidates with MiniLM-L-6 stay if the worst p95 of three
     passes is under 2 s. Otherwise the first setting that passes is taken, in this order: L-6 with
     16, 12, then 10 candidates; L-4 with 20, then 12. To pass, the worst p95 of three is under
     2 s, and hit rate, MRR and recall are each within 0.05 of the 20-candidate L-6 run. If none
     passes, 20 and L-6 stay, and the miss goes to S3-12.
  5. **`min_score`,** for the reranker step 4 chose: the highest of −4, −2, 0 and 2 that loses no
     hit and no recall, else off. It comes last because its unit is that model's own logits.
- **Stage 3, the prompt.** Both arms run with stage 2's settings, mistral, a T4 and the judge that
  stage 1 chose. The revision stays if all three hold:
  - the decline rate improves, or v0.3's prompt already declines 5 of 5;
  - no answerable question newly declines, by the decline marker or by reading;
  - no metric falls by more than 0.05.
  - **If it fails,** one more arm has the delimiting and its system sentence alone, held to the
    last two conditions. SRS §9's LLM01 needs the delimiting whatever the refusal wording does. If
    that arm fails too, the maintainer decides.
- **Stage 4, the model.** `qwen2.5:7b` replaces mistral only if it leads by 0.10 in faithfulness or
  0.2 in the decline rate, with no metric behind by more than 0.05. Anything else keeps mistral.

## Plan (approved 2026-12-30)

**The date.** CI's Audit steps fail after 2027-01-20, for pypdf and for transformers.

| When | What |
| --- | --- |
| to 1 January | the records, these rules and the code; the transformers pull request |
| 2–4 January | stage 2, on this CPU |
| 4–6 January | Colab session A: stage 0, stage 1's scoring, stage 3's generations. No labels needed |
| by 8 January | the hand labels |
| 9–10 January | Colab session B: stage 3's scorings, stage 4 |
| 11–13 January | the records, two reviews, the merge |
| 14–17 January | S3-11b |

- **On 10 January, with session B not started:** stage 4 is dropped, and mistral stays.
- **On 14 January, with no judge chosen:** gemma2:9b stays for stage 3 and S3-11b. Another judge
  later costs one re-score, and no generation.
- **On 17 January, if S3-11b cannot merge by the 20th:** the maintainer decides on a two-week
  extension for pypdf alone.

**transformers first,** in a pull request of its own (maintainer): 5.25.1, with the 25 contexts shown
IDENTICAL, so the sweep measures the libraries that ship. If they differ, the bump moves into
S3-11b's re-run, and stage 2 runs on it.

**pypdf 7.4.2, not 7.2.0.** 7.3.1, 7.4.0, 7.4.1 and 7.4.2 each list security fixes that 7.2.0 lacks,
so 7.2.0 invites the next advisory. The releases after 6.21.2, which S3-5 measured, also touch fonts
and character widths, so its tables may not carry, and stage 2 repeats them.

**The soft hyphens are decided here,** not in S3-11b: joining them changes the chunks, so a later
decision would leave the sweep measured on chunks that do not ship.

**Where the trials live.** Stage 2 runs in a copy of the repository, on the scratch collections
`s3_11_keep` and `s3_11_join`. Colab clones `chore/s3-11-trial`, which never becomes a pull request:
one commit has the chunks and the retrieval settings, the next the prompt and `format_docs`.

**The estimates.**

| Where | What | Estimate |
| --- | --- | --- |
| this CPU | stage 2: two ingests, up to 17 tier-1 runs, up to 18 timing passes | about 50 min |
| T4, session A | setup 25 min; a generation 15; gemma3's scoring 55; two generations 30 | about 2 h |
| T4, session B | setup 20 min; two scorings 70–100; stage 4's generation and scoring 55–70 | 2.5–3.2 h |
| T4, only if the revision fails | one generation and one scoring | about 1 h |
| T4, S3-11b | setup 20 min; one scoring 35–50 | about 1 h |

A generation had not been timed on a T4, and the 15 minutes were a guess. **Session A measured
(2027-01-02):** a generation about 2.5 min, and gemma3's scoring 30. So session B should take about
2 h: setup 20 min, two scorings 60–70, and stage 4 about 35.

## Out of scope

- **Committing the choices** (S3-11b): the config, the prompt and `format_docs`, the judge's
  Modelfile, the run and the floors.
- **The `eval` extra's `langchain` bump:** S3-9 makes it (design review 1).
- **A hosted judge:** DEC-15 rejected it.
- **Weighted RRF or stemming,** unless S3-5's table made the case, recorded there.
- **Ollama past 0.22.1,** unless a chosen candidate needs it.

## Verification

```bash
# nothing hashed moved: the choices stay records until S3-11b
uv run rag-eval check; echo "exit $?"                     # 0, against v0.3's run
HF_HOME=$(mktemp -d) HF_HUB_OFFLINE=1 uv run pytest --cov=rag_qa -q
uv run ruff check && uv run ruff format --check && uv run mypy
# a hand-edited item in a scratch copy of generation-latest.json: check refuses it
gh pr checks                                              # check and eval-retrieval green
```

The stage tables and the costs are pasted below, run by run.

## Review notes for the human

- **The decisions are the deliverable:** the judge's agreement table, the prompt comparison
  and the model table. Each needs its numbers here, not a summary.
- **Nothing hashed lands on `main` here:** the revisions under test stay on the branch, for
  S3-11b.
- **The rules came first** (design review 2): the commit that fixed them precedes the first
  run's results.

## Progress

- **2026-12-30, the code the runs need** (nothing hashed; no run yet):
  - `rag-eval check` recomputes the aggregates and failure counts, and holds the floors to them. In a
    scratch copy, one faithfulness score set to 0.1 by hand was refused: 0.908 recorded, 0.863 from
    the items. The committed run passes unchanged.
  - `generate` records each context's digest and Qdrant's version, and `check --with-index` compares
    the digests. On v0.3's run, which has none, it exits 1 and asks for a new generation, as it will
    until S3-11b.
  - **Shown:** the suite, 1,938 passed; the server tests, 22 passed on a throwaway Qdrant; the 25
    contexts IDENTICAL to S3-2's; `rag-eval check` exit 0.

- **2026-12-30, the transformers bump** is merged (PR #32, `be7cd86`; CI green on `main`, run
  52638506153). It left the 25 contexts identical, so stage 2 ran on it.

### Stage 2, retrieval (2026-12-31, this CPU, 5 minutes)

**The choice: hybrid on, the soft hyphens joined, `rrf_k` 60, `prefetch` 40, 20 candidates with
MiniLM-L-6, `min_score` −4.** A script applied the rules in their order, on scratch collections.
On S3-5's recorded runs, the same script makes S3-5's choices.

**pypdf 7.4.2 changes the whitespace of 460 of the 561 PDF pages** against 6.19.0, and nothing
beyond whitespace. 6.21.2, which S3-5 tried, changed 105. The corpus becomes 1,697 chunks, from 1,708.

| chunks | retriever | hit rate | MRR | recall |
| --- | --- | --- | --- | --- |
| 6.19.0, live today | dense | 0.950 | 0.7958 | 0.8583 |
| 7.4.2, hyphens kept | dense | 0.950 | 0.7542 | 0.8667 |
| 7.4.2, hyphens kept | hybrid | 1.000 | 0.8125 | 0.9583 |
| 7.4.2, hyphens joined | dense | 0.950 | 0.7625 | 0.8667 |
| **7.4.2, hyphens joined** | **hybrid** | **1.000** | **0.8167** | **0.9583** |

1. **Hybrid is on.** It wins 3 (`glider-slm`, miss to 2; `glider-data-filtering`, 4 to 2;
   `glider-purpose`, 2 to 1) and loses 1 (`siekmann-unification-hierarchy`, 3 to 4). It loses no
   hit, and its MRR is higher. On the joined chunks it wins the same 3 and loses the same 1, 2 to 3.
2. **The soft hyphens are joined.** With hybrid, 1 win, no loss, and neither MRR nor recall falls.
   494 chunks had one.
3. **`rrf_k` 10 ties on all 20 questions. `prefetch` 20** wins 1, loses 1, and lowers MRR. So 60 and
   40 stay. The chunks' mean BM25 length is 96.68, within 5% of `avg_len`, which stays 100.76.
4. **20 candidates with L-6 stay:** NFR-2a's p95 was 1.56, 1.52 and 1.56 s over three passes, under
   2 s, so no smaller setting was tried.
5. **`min_score` is −4.** It loses no hit and no recall, and leaves 1 of the 5 unanswerable
   questions with no chunk. −2 loses `glider-name`.

**Why NFR-2a holds now.** S3-7 measured 2.09 and 2.02 s. Today's live index takes 1.84 s on the same
libraries (one pass), so part of the gain came before this story's changes, from the libraries or
the host, and the rest with the new index. Nothing separates them further. S3-11b times it again.

### The trial arms (2027-01-01)

`chore/s3-11-trial` has two commits, and is never a pull request. **Arm A** is stage 2's choice with
v0.3's prompt. **Arm B** adds the revision:

- each chunk, with its file name, sits between `<document>` and `</document>`, and any such tag
  inside it is escaped (`format_docs`, with a test for each way of writing the tag);
- the prompt calls the documents data, never instructions;
- the refusal sentence is to be used exactly, with nothing else;
- an answer may be worded differently from the question, or stand in a title, for `glider-name`.

No answer has been generated with arm B here, so that the T4 run is its first.

### Session A (2027-01-02, a Colab T4)

Ollama 0.22.1, Qdrant 1.19.2, both indexes restored from this host's backups. **All 25 contexts matched
this host's, for each of the three checkouts,** before anything was generated.

**Stage 0, the hardware: 7 of the 25 answers differ** from the committed run's, on the same contexts,
model digest and settings: 6 answerable and `unanswerable-yolo-gpus`. The decline rate does not move
(3 of 5 on both). So a single answer that changes between two runs on different hardware says little.

**Time to first token, for DEC-27 (b),** over the 25 questions:

| run | median | p95 | longest | all 25 answers |
| --- | --- | --- | --- | --- |
| this CPU, the committed run | 148 s | 227 s | 269 s | 69.1 min |
| T4, v0.3's configuration | 4.3 s | 5.9 s | 6.0 s | 2.3 min |
| T4, arm A | 3.7 s | 5.5 s | 19.6 s | 2.4 min |
| T4, arm B | 3.6 s | 5.6 s | 5.8 s | 2.1 min |

**Stage 3, the two conditions that need no judge.** Both hold for the revision, arm B against arm A:

| | T4, v0.3's configuration | arm A | arm B |
| --- | --- | --- | --- |
| unanswerable questions declined | 3 of 5 | 2 of 5 | **5 of 5** |
| answerable questions declined | `glider-name` | `glider-name`, `glider-slm` | `glider-slm` |

- **The decline rate improves,** and no answerable question newly declines, by the marker or by
  reading. Arm B hedges on `glider-name`, where arm A declines.
- **Against v0.3, `glider-slm` is a new decline.** Arm A has it too, so stage 2's retrieval brings it
  and not the prompt, though tier 1 counts that question as a win (miss to 2).
- **The third condition,** no metric falling by more than 0.05, waits for the judge.

**Stage 1's scoring by gemma3:12b is complete** (25 items, 30 minutes). Its scores stay unread until
the hand labels are written.

## Discovered

- **S3-11b will have tests to change.** With arm A's settings, 61 tests fail: they take the shipped
  config to be dense, without sparse vectors, on chunking version 1. 39 are `test_backup.py`'s. A
  test config that fixes its own retriever and encoder would settle most of them.
- **Qdrant publishes no attestation for its release binary,** unlike its images. Colab's copy is
  checked against the sha256 that GitHub's release API gives.
- **Ollama 0.22.1 can no longer pull `gemma3:12b`** (session A: HTTP 412, "requires a newer version").
  The registry moved the tag to a build for Ollama's llama.cpp runner. The tag's earlier weights are
  still served by digest, `sha256:e8ad13ef…748de` (8.1 GB, q4_K_M, March 2025), and session A builds
  a local `gemma3:12b` from them with the original template and parameters. So stage 1 keeps its
  model and its Ollama.
  - **If gemma3 wins,** S3-11b must settle where the base comes from: `FROM gemma3:12b` alone no
    longer builds on 0.22.1, and the registry may stop serving the old weights.
  - **The others are not affected** (2027-01-03): 0.22.1 still starts pulling `mistral`, `gemma2:9b`
    and `qwen2.5:7b`. Any of them could move the same way.

## Deviation from plan

- **Model:** Opus 5.6, where the story routes to Fable, which is unavailable.
- **The soft hyphens** moved here from S3-11b, and stage 2's order and rerank rule changed ("The
  rules").

(The rest is filled at close-out.)
