# S3-10: Backup and restore

| | |
| --- | --- |
| **Status** | Done (2026-12-29), and merged on 2026-12-29, 18:18 UTC: PR #31 on `feat/s3-10-backup-restore`, merge commit `90e31e9`. CI was green on the PR's last head, `569be51` (run 52578745318), and is green on `main` after the merge (run 52584127557). Every Verification command has run, the live drill included (below, "Verification record"). Plan approved 2026-12-29 (below, "Plan"), on Opus 5.6. |
| **Closes** | SRS §11 (backup and DR: a scheduled snapshot of the store and its manifest, a documented restore runbook, stated RPO and RTO); DEC-25 |
| **Depends on** | S3-9 |
| **Model** | opus |
| **Plan-first** | yes |
| **Branch** | `feat/s3-10-backup-restore`. Risky: a restore switches the live index. |

## Goal

The index can be backed up on a schedule and restored in minutes, and both are proven
against a real Qdrant server: local mode has no snapshots (the maintainer's addition to
DEC-3). A published generation is never written again, so its snapshot is consistent
without pausing anything. A restore is one more generation and one more alias switch, so
DEC-19's guarantees hold through it: all or nothing, and the previous generation kept. The
README states what is lost and how long recovery takes. Design: ARCHITECTURE.md §3.1, DEC-25.

## Scope

- **`rag_qa/backup.py`, the entry point `rag-backup`.**
  - **`create`**, under the writer lock, so recovery cannot delete the collection while it
    is snapshotted:
    1. `create_snapshot` of the alias's target;
    2. download it to `paths.backups/<collection>/` (default `backups/`, overridden by
       `RAG_BACKUP_PATH`, gitignored), beside a sidecar JSON: the generation, the whole
       manifest (a few hundred bytes a document), Qdrant's sha256, the server's version and
       the time;
    3. verify the download against the checksum;
    4. delete the server's copy, in a `finally`. A snapshot file outlives its collection and
       cannot be listed or downloaded once the collection goes, so nothing could clean it up
       later (DEC-25, design review 2);
    5. keep the newest `--keep` (7).
  - **`list`:** what is on disk, newest first, with the sidecar's summary.
  - **`restore FILE`,** holding the writer lock from its recovery to the end, as `create` and
    `rag-ingest` hold it (DEC-25, design review 1: with the lock taken only to switch, an
    ingest starting mid-restore would delete the uploaded generation as a crash's orphan, or
    publish over the restore). **Every refusal comes before the recovery,** which deletes, so a
    refused restore changes nothing (the plan):
    1. verify the checksum;
    2. refuse a snapshot the config cannot use, from its sidecar. The whole manifest must load
       under the current model, and `check_index`'s rule must pass: the embedder's identity,
       and the sparse one with a hybrid retriever (design review 2; the first draft checked
       only the embedder). Then refuse a server Qdrant does not support for the snapshot, and
       an alias that is not ours: a collection of its own, or an alias of something else
       (`in_the_way`, as `rag-ingest` asks), since the switch would replace it whatever it
       names (the plan);
    3. take the writer lock, and recover, as `rag-ingest` does first;
    4. check that the new name is free, then upload under it, through Qdrant's
       `snapshots/upload` endpoint:
       `client.http.snapshots_api.recover_from_uploaded_snapshot(collection_name, wait,
       priority, checksum, snapshot)`, the only way `qdrant-client` exposes it (checked).
       **Uploaded to a name that exists, Qdrant replaces that collection's data in place:**
       given the alias's name, it overwrote the live generation, with no switch (checked,
       design review 2). So restore refuses a name taken by a collection or an alias. The
       checksum goes with the upload, and a wrong one is refused with a 400, leaving nothing;
    5. delete the copy the upload left in the server's `snapshots/` folder, then write the
       manifest whole, with `generation` corrected;
    6. switch the alias, then recover.

    It prints what it replaced, and says how to switch back (the previous generation is
    kept). `--dry-run` stops after step 2.
  - Exit codes as `rag-ingest`'s: 0 done, 1 failed after starting, 2 could not start.
- **The vectorstore seam:** `snapshot(store, generation, dest)` and
  `restore(store, path, manifest, *, sha256)`. `backup.py` never imports `qdrant_client`
  (the architecture test), nor `chain`: the compatibility rule moves to `components.py`, and
  the writer lock to a module of its own.
- **Schedule:** README's cron line and systemd timer, each trying again 5 minutes later when an
  ingest holds the writer lock, and a `docker compose run` line for a host without uv.
  **Deferred** (maintainer, 2026-12-29, from the pre-v1.0 review): `create --every` and the
  compose `backup` profile. A looping service that contends for the writer lock is not needed
  for what cron does.
- **`tests/conftest.py`** (the pre-v1.0 review's F-13): `isolate_env` sets `RAG_QDRANT_URL` to
  a closed port, except for the `qdrant_server` tests, and the suite refuses a
  `RAG_TEST_QDRANT_URL` that looks like a live server.
- **Tests.**
  - **Hermetic:** the sidecar, the checksum verification, the refusals, retention and the
    lock, with the snapshot calls faked.
  - **`qdrant_server`, in CI's `eval-retrieval` job against its service container:** on a
    small collection, create, download, checksum, restore, switch, then a query that
    returns the same points.
  - **Its first assertion:** the restored generation carries the manifest in its metadata. A
    collection's `config.json` holds its metadata, so a snapshot should carry it (design
    review 1). Design review 2 ran the round trip against the server: the metadata, the
    payload index on `metadata.source` and every point came back. The sidecar's copy stays
    the fallback.
  - **Nothing left behind** (design review 2): a restore to a taken name is refused before
    any upload, and after `create`, `restore` and `recover`, the server's `snapshots/` folder
    holds nothing of ours. `recover` deletes a generation's snapshots before the generation.
- **README: "Backup and restore",** a runbook.
  - **It opens with everything to back up,** and what restores it: the corpus and
    `config*.yaml`, `var/api-keys.json`, `.env`, the `caddy-data` volume, and the index.
  - **The commands,** and checking a backup's sidecar.
  - **Restoring, then switching back** if needed. A switch back by hand makes the generation
    switched away from a newer orphan, which the next ingest deletes (design review 2). And
    a restore keeps whatever was live as the previous generation: over a bad ingest, that is
    the bad one, and the older good one goes (the plan).
  - **A lost live collection:** its alias goes with it, the previous generation survives
    (DEC-19), and one line points the alias at it.
  - **Never delete `snapshots/tmp/`** on Qdrant's volume: uploads land there first, and
    without it every upload fails.
  - **Copying `backups/` off the host** (an rclone or `aws s3 sync` line): the operator's
    step, an SRS difference.
  - **RPO:** the backup interval for the index. The corpus and git are the source of truth,
    and their backup is the operator's.
  - **RTO:** about a minute from a snapshot; a re-ingest from the corpus, from NFR-3's
    table.
  - **No alert fires on a stale backup:** a scheduled run has no metrics listener.
    `rag-backup list` shows the newest; check it after any change to the schedule.

## Out of scope

- Uploading to object storage from the code; Qdrant's own S3 snapshot storage.
- Backing up the job database or the keys file. The README says to back the keys file up with
  `var/` ("Access", since S3-8's second review): it holds hashes only, so a copy gives away no
  token, and without it every key must be made again.

## Verification

```bash
uv run rag-eval check; echo "exit $?"                     # 0
HF_HOME=$(mktemp -d) HF_HUB_OFFLINE=1 uv run pytest --cov=rag_qa -q
# the server tests, against a throwaway Qdrant, never the live one (caveat 43)
docker run -d --rm --name qdrant-test -p 127.0.0.1:16333:6333 <the image and digest in compose.yaml>
RAG_TEST_QDRANT_URL=http://127.0.0.1:16333 uv run pytest -m qdrant_server -q   # snapshot round trip
docker stop qdrant-test
uv run ruff check && uv run ruff format --check && uv run mypy

# the drill, on the real index. Since S3-9 the stack's Qdrant wants its key, which settings
# never read from .env: load it into this shell first (caveat 32)
set -a; . ./.env; set +a
uv run rag-eval retrieval --contexts-out ~/dev/rag-s3-10/before.json
diff ~/dev/rag-s3-2/contexts-qdrant.json ~/dev/rag-s3-10/before.json && echo IDENTICAL   # §3.5
uv run rag-backup create && uv run rag-backup list
# first prove the backup elsewhere: restore it into a throwaway Qdrant, contexts IDENTICAL.
# Then, once the maintainer has agreed, restore with the live index intact: its recovery deletes
# the fake generation, and leaves the original as the previous one ("Plan", the drill)
uv run rag-backup restore backups/rag_qa/<newest>.snapshot
# lose the index: delete the restored generation, never the original. The alias goes too:
#   curl -s -X DELETE -H "api-key: $RAG_QDRANT_API_KEY" 127.0.0.1:6333/collections/<restored>
# then
uv run rag-query; echo "exit $?"                           # 2: no index, and it names the original
time uv run rag-backup restore backups/rag_qa/<newest>.snapshot   # RTO, measured
# the previous generation survived the loss, and the server keeps no snapshot of ours
curl -s -H "api-key: $RAG_QDRANT_API_KEY" 127.0.0.1:6333/collections \
  | jq -r '.result.collections[].name'
docker compose exec qdrant find /qdrant/snapshots -type f -not -path '*/tmp/*'   # nothing
uv run rag-eval retrieval --contexts-out ~/dev/rag-s3-10/after.json
diff ~/dev/rag-s3-10/before.json ~/dev/rag-s3-10/after.json && echo IDENTICAL
docker compose run --rm --no-deps --entrypoint rag-backup -v "$PWD/backups:/app/backups" app create
gh pr checks
```

## Review notes for the human

- **Restore's order:** every refusal (the checksum, the config, the server's version, the
  alias), then the lock, recover, upload under a new name, correct the metadata, switch,
  recover. The lock is held from the first recovery to the end.
- **A failure before the switch** must leave the live index untouched, and nothing behind
  but an orphan generation, which recovery removes.
- **No taken name, no leftover** (design review 2): restore refuses a name that exists, and
  no snapshot file of ours stays on the server.

## Plan (approved 2026-12-29)

**The finding that changed the order.** The live server held the real generation (2026-10-19,
1,708 points) and a newer fake one (2026-10-26, 7 points, complete; STATUS.md, "Now").
`recover` keeps the live generation and the newest one older than it. On a throwaway Qdrant
with that layout:

- **restore, switch, recover,** as this story first had it, kept the fake as "the previous
  generation" and deleted the real one;
- **the live generation deleted first,** as the drill first had it, left the fake as the only
  survivor, which `rag-query` would have named as the one to point the alias at;
- **recover, restore, switch, recover** deleted the fake, and kept the real one.

**The maintainer's decisions** (2026-12-29):

1. `create --every` and the compose `backup` profile are deferred, as the pre-v1.0 review
   proposed.
2. `isolate_env` sets the closed port only. In scratch copies of the suite, the URL alone broke
   2 tests. A collection name beside it broke 92, because the variable overrides the
   `collection` a test passes.
3. `restore` refuses a server the snapshot does not suit. Qdrant's documentation allows the
   same minor version, at the same patch or a later one, and the next minor.

**Four fixes from the maintainer's review of the plan:**

1. **An alias that is not ours is refused,** by `in_the_way`, as `rag-ingest` does: the switch
   replaces the alias whatever it names.
2. **Every refusal runs before the recovery,** which deletes. A refused restore, or a
   `--dry-run`, changes nothing.
3. **The server tests are exempt from the closed port.** `RAG_QDRANT_URL` overrides a store's
   `url` even when a test passes a client, and the snapshot calls use a client of their own.
4. **The `docker compose run` line** needs `--no-deps` (it would start Ollama and the pull),
   `--entrypoint rag-backup` (the image starts `rag-serve`), and a `./backups` mount made
   with `mkdir -p` first, or Docker makes it as root.

**Measured for the plan,** on 1,708 random points at 384 dimensions: a snapshot of 8.3 MB,
created in 0.2 s and uploaded in 0.4 s. The manifest, the payload index and every point came
back. `qdrant-client` 1.19.1's `get_snapshot` cannot download one: it parses the file as JSON.

**The drill's order.** Before the maintainer is asked:

1. save the contexts, IDENTICAL to S3-2's;
2. rehearse all of it, the deletion included, on a throwaway Qdrant that requires a key;
3. back up the live index, and copy the backup out of the repository;
4. restore that backup into the throwaway: contexts IDENTICAL.

After the maintainer agrees:

5. restore it on the live server with nothing deleted, which leaves two real generations;
6. delete the restored one, once the original is seen complete with its 1,708 points;
7. `rag-query` exits 2 and names the original;
8. restore again, timed: contexts IDENTICAL, the original kept, no snapshot file left.

The original is never deleted. The fallbacks, in order: point the alias at it, restore the
backup, re-ingest.

## Verification record (2026-12-29)

| Check | Result |
| --- | --- |
| `rag-eval check` | exit 0 |
| the suite, hermetic, with coverage, on the finished tree and a plain `uv sync` | 1900 passed, 28 skipped, 5 xfailed; 98%. With the `eval` extra, 1913 passed and 21 skipped: the server tests alone |
| the `qdrant_server` tests, on a throwaway on 16333 | 21 passed; no snapshot file left on the server |
| 22 mutants of `backup.py` and the store's snapshot code | all killed |
| `ruff check`, `ruff format --check`, `mypy` | clean |
| the live index's contexts, before | IDENTICAL to S3-2's |
| the drill rehearsed on a throwaway that requires a key, with a complete 7-point generation newer than the live one | the fake deleted, the original kept throughout, `rag-query` exit 2 naming the original, contexts IDENTICAL, no snapshot file left |
| a restore of the real corpus (1,708 chunks, 10.2 MB), start-up included | 1.3 s |
| the live index backed up, the backup copied out and restored into the throwaway | contexts IDENTICAL; the live alias and generations unchanged |
| the README's `docker compose run` line, from a rebuilt image | `create` and `restore --dry-run` exit 0 |
| the README's cron line with the lock held at first; the systemd units | the retry succeeded; `systemd-analyze verify` clean |
| Caddy's data copied out of one container and into another | the same CA root |
| the live drill, agreed by the maintainer (09:09 UTC) | passed, below |

**The live drill,** on the backup of 02:13:04Z (sha256 `2fd68559…fc515`):

| Step | Result |
| --- | --- |
| restore, with nothing deleted by hand | exit 0; its recovery deleted the fake generation, and the original became the previous one; contexts IDENTICAL to S3-2's |
| the restored generation deleted, once the original was seen complete with 1,708 points | the alias went with it; `rag-query` exit 2, naming the original |
| the same backup restored again, timed | exit 0 in 1.3 s, start-up included |
| after it | contexts IDENTICAL to S3-2's and to those before the drill; tier 1's floors met; the original kept; no snapshot file on the server |

The live index is now `rag_qa--gen-20261229T090943252597Z-782721e8`, a copy of the
original (`…7f20891e`), which is kept as the previous one.

## Discovered

- **`qdrant-client` 1.19.1 cannot download a snapshot:** `get_snapshot` parses the file as JSON
  and raises. The store streams it through the REST client's own httpx client, key included.
- **An empty folder stays** under the server's `snapshots/` for each generation snapshotted or
  restored. The files are gone, and nothing in the API removes the folder.
- **`docker compose run --no-deps` still creates the stack's missing volumes,** empty. A host that
  runs the stack has them already.

## Deviation from plan

- **The loop and the compose `backup` profile are deferred** (the maintainer's decision 1). README has a
  cron line, a systemd timer and a `docker compose run` line instead.
- **The compatibility rule is `components.index_mismatch`,** not a call into `chain`: ARCHITECTURE
  §3.2 says `backup` never imports it. The writer lock is `writer_lock.py`, for the same reason.
- **The seam's signatures:** `snapshot` returns the file's sha256, and `restore` takes it and the
  manifest, so `backup.py` alone knows the sidecar.
- **`restore` refuses more than the story first asked:** a server the snapshot does not suit, and an
  alias that is not ours.
- **The suite refuses a `RAG_TEST_QDRANT_URL`** whose server requires a key or holds the `rag_qa`
  alias, beyond F-13's closed port.
- **Model:** Opus 5.6.

## First review (2026-12-29, Sonnet 5.6, on `830fbfd`)

No defect in the restore order; the scope, the plan's four fixes and the deviations match the
code. Eight findings, all fixed:

| # | Finding | Fix |
| --- | --- | --- |
| 1 | after a restore run in Docker, the printed switch-back `curl` named `qdrant:6333`, which the host cannot resolve, and `-s` hid the failure | `curl -sS`, and the published `127.0.0.1:6333` for the stack's name |
| 2 | the runbook copies Caddy's CA private key to `./caddy-data`, which git did not ignore | ignored, and in the hygiene test's pattern |
| 3 | a switch that failed and could not be read back was reported as "Nothing was published" | its error is marked `outcome_unknown`; restore says so and prints how to look |
| 4 | three 500s from a snapshot listing opened the breaker, which then refused the orphan's deletion, on every run | snapshot listing and deletion are retried outside the breaker, as the module docstring already said |
| 5 | no test held the snapshot client's key or timeout, the prune failure, or `recover` stopping on an unreachable server | tests added |
| 6 | a failed deletion of the upload's copy stopped a restore whose upload had succeeded | a warning |
| 7 | an unreadable backups folder: a traceback from `restore`, "No backups" from `list` | both exit 2 with the reason |
| 8 | a failed rename of the sidecar left a snapshot that is no backup | the snapshot is removed |

Finding 4 replaces a line of "Discovered", which had accepted the breaker's behaviour.

**After the fixes:** the suite 1917 passed, 28 skipped, 5 xfailed, 98%; the `qdrant_server`
tests 21 passed on a throwaway, no snapshot file left; `ruff`, `mypy` and `rag-eval check`
clean; 13 mutants of the fixes, all killed. The live drill was not run again: it ran before
these fixes, which change the restore's error and cleanup paths, not its order.

## Second review (2026-12-29, Sonnet 5.6, on `f860d22`)

The risky parts, on a throwaway Qdrant and compose projects of their own. Findings were reported
from the code, then reproduced before fixing.

| # | Finding | Reproduced | Fix |
| --- | --- | --- | --- |
| 1 | an upload that failed to recover left a full copy of the snapshot on Qdrant's volume, which the API could no longer list | two copies after two restores of a truncated file | an empty collection of that name lists it, deletes it and is dropped |
| 2 | README's Caddy backup, run a second time, wrote into `caddy-data/data/` and left the first copy on top | yes, with `docker cp` | `cp caddy:/data/.` |
| 3 | `--keep` counted any snapshot with a sidecar, so renamed or truncated copies took real backups' places | read from the code | only the tool's own names, of the sidecar's size, are counted or deleted |
| 4 | SIGTERM skipped the cleanup, and the server's copy then looked like someone else's | exit 143, one file left | SIGTERM unwinds the command, and `create` warns about snapshots already there |
| 5 | a restore over an unusable live generation kept it as "previous" and deleted the good one | yes | `recover` keeps the newest older generation that is complete and holds the chunks its manifest lists |

An upload onto the alias replaces a generation's points and keeps its metadata, so finding 5
needs the count: by its metadata the generation still reads as complete. An overwrite with the
same number of chunks still goes unnoticed. `rag-ingest` uses the same rule.

**Accepted, not fixed (6, a nit):** after a lost live collection, a restore killed between marking
its generation complete and switching leaves a complete orphan, which the retry's next prune
keeps in place of the older one. The window is two requests long.

**Also run:** `kill -9` after the upload, before and after the metadata write and after the
switch, each followed by a restore that exited 0 and left the live generation and one previous;
the README's cron line, with and without the lock held, its systemd service, and its
`docker compose run` line on an image built from the fixes; `docker stop` mid-download (exit 143,
nothing left). Not run: questions through the API during a restore, which needs a model run.

**After the fixes:** the suite 1921 passed, 29 skipped, 5 xfailed; the `qdrant_server` tests 22
passed, 1 skipped; `ruff`, `mypy` and `rag-eval check` clean; 6 mutants, all killed. The live
index was not touched.
