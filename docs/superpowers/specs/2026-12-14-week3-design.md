# Driving Scenario Miner — Week 3 Design: Orchestrated Pipeline, Snapshots, Near-Duplicates

Date: 2026-12-14
Status: approved by the owner (2026-12-14)

## Intent

Week 3 is the evidence for the **MLOps Engineer** application (MotifDrive). The posting
asks for an orchestrated pipeline (Airflow/Prefect) with retries, alerting and
observability; dataset versioning that ties every model to its data; and CI for ML.

Today the project runs as four commands typed by hand (`ingest`, `index`, `tag`, then
the API computes coverage on read). Nothing records which data, code and rules produced
the current tags, CI never runs the pipeline, and the data never changes, so a scheduled
pipeline would only redo the same work.

Week 3 turns this into a pipeline that processes **data drops** (new recordings arriving
over time), saves an immutable, verifiable **snapshot** after each drop, marks
**near-duplicate** frames, retries through a real (injected) outage, and alerts when
retries run out.

## The two-minute demo (the acceptance test)

An interviewer must be able to see all of this in two minutes without reading code. One
command runs drop 1 and then drop 2 and prints a summary; the Prefect dashboard shows the
same runs. The intended terminal output (numbers illustrative):

```
drop 1: 5 new scenes, 1,212 frames -> snapshot v1 saved
drop 2: 5 new scenes, 1,212 frames
  attempt 1 failed: database unreachable (simulated outage) - retrying in 5 s
  attempt 2 failed: database unreachable (simulated outage) - retrying in 10 s
  attempt 3 succeeded
  new tags: night +108, first_in_line +31, ...
  near-duplicates marked: 410
  snapshot v2 saved (code a1b2c3d, rules-v2, ViT-B-32)
drop 1 again: 0 new scenes, snapshot v1 unchanged
```

Plus, separately:
- `verify v2` rebuilds the tags from the snapshot's recorded inputs and prints
  "tags rebuilt: 705/705 identical, embeddings checked: 20/20 within tolerance".
- A run whose retries are exhausted sends an alert that appears in the local alert inbox
  (and in Slack, if a webhook URL is configured).

## Goals

1. **Prefect pipeline** (flow `process_drop`) with tasks ingest → index → tag →
   near-duplicates → snapshot, each with retries (3 attempts after the first, backoff
   5 / 10 / 20 s) and a failure hook that sends an alert when retries are exhausted.
2. **Data drops**: mini split into drop 1 and drop 2, processed incrementally. Only new
   scenes are ingested, embedded and tagged; re-running a processed drop is a no-op.
3. **Snapshots**: immutable, numbered dataset versions in Postgres, exported as a readable
   JSON manifest, each verifiable by rebuilding its tags.
4. **Near-duplicate marking** with a cut-off checked by eye by the owner (replacing the
   provisional 0.95).
5. **Fault injection**: `--inject-outage` causes a real database outage during a run, long
   enough that two attempts fail before the third succeeds.
6. **Alerting**: a webhook alert when a task exhausts its retries, delivered to a local
   alert inbox by default and to Slack when configured; a test proves it fires.
7. **CI for ML**: CI runs the pipeline end to end on the synthetic test fixture, including
   an injected failure, a retry, an exhausted-retry alert and `verify`.
8. **Docs**: README demo section (recorded output + dashboard screenshot), design-decisions
   entries with measured numbers and "Say it" lines.

## Non-goals (week 3)

- Training models or experiment tracking (week 4; week 4 trains on a named snapshot).
- Scheduling / cron triggers. Drops are run on demand; the pipeline is what matters.
- Kubernetes, cloud deployment, Prefect Cloud.
- Deleting data. Near-duplicates are marked, never removed from the database.
- Versioning code or model weights inside snapshots (they record identifiers only).

## Anti-goals (failure even if it technically works)

- **It looks fake or staged.** Any simulation is labelled as such in the output.
- **The interviewer needs to read code to believe it.** The demo output and dashboard
  must show drops, retries, the snapshot diff and the alert.
- **A snapshot can't rebuild its results.** `verify` must actually rebuild, not compare
  stored values with themselves.
- **Retries are never shown working.** The demo must show failed attempts followed by a
  success, from a real connection failure, not a raised exception in our own code.
- Calling near-duplicates "removed" anywhere (output, UI, docs).

## Constraints

- Everything from weeks 1–2 still holds: Docker Compose, ports bound to 127.0.0.1,
  nuScenes data and images never committed, no AI attribution in commits, `ruff check`
  and the full test suite green, tests use real Postgres + pgvector with a fake embedder.
- Runs on the owner's Windows machine (8 CPUs, no GPU) and on GitHub Actions.
- CPU embedding of 1,212 frames takes several minutes (see "Embedding cache" below).
- Prefect 3.x, pinned to an exact version.

## Approaches considered

1. **Prefect with its web dashboard (chosen by the owner).** A Prefect server runs as a
   Compose service at http://localhost:4200; the interviewer sees the run timeline with
   failed attempts in red, then success, next to the terminal summary. Cost: one more
   service.
2. **Prefect without a server.** Simpler, but retries only show as log lines.
3. **Airflow.** Heavier (scheduler, webserver, metadata DB) for a single-machine demo.

Snapshot storage:
1. **Own snapshot tables in Postgres + JSON manifest export (chosen by the owner).** The
   dataset lives in Postgres, so it is versioned there as immutable manifests with
   content hashes — the same idea as DVC/lakeFS, applied to rows.
2. **DVC.** Versions files, so it would version database dumps: one more tool, no more
   provability.

## Architecture

```
drops.toml ──> scenario-miner run-drop / demo ──> Prefect flow process_drop
                                                   ├─ ingest_new_scenes   (retries)
                                                   ├─ index_new_frames    (retries)
                                                   ├─ tag_new_scenes      (retries)
                                                   ├─ mark_near_duplicates(retries)
                                                   └─ create_snapshot     (retries)
                                                   on failure (retries exhausted) -> alert webhook
app ──> toxiproxy:5433 ──> db:5432        (all pipeline DB traffic goes through the proxy)
prefect-server (UI :4200)   alert-inbox (:8600, prints/keeps alerts)
```

New Compose services: `prefect-server` (pinned image), `toxiproxy` (pinned
`ghcr.io/shopify/toxiproxy`), `alert-inbox` (our image, tiny HTTP receiver). All ports on
127.0.0.1. The existing `api`/`ui` keep connecting to `db` directly; the pipeline
connects through toxiproxy so the outage affects only pipeline runs.

### Data drops

- `drops.toml` (committed) lists drops by scene name. Split rule: scenes sorted by name;
  drop 1 = first 5 (scene-0061, 0103, 0553, 0655, 0757), drop 2 = last 5 (0796, 0916,
  1077, 1094, 1100). Not chosen for effect; the sort happens to put all three night
  scenes in drop 2, which the docs say plainly.
- The output and README call this "simulated arrival of recordings": mini is one
  download, split to behave like recordings arriving over time.
- Incremental rules: ingest only scenes not in `scenes`; index only frames with no
  embedding (already true); tag only the drop's scenes (tags depend only on the scene's
  own samples, so per-scene tagging gives the same rows as a full run — a test pins
  this). The existing full `ingest`/`index`/`tag` commands keep working.
- A drop already fully processed → "0 new scenes, snapshot vN unchanged"; no new
  snapshot.

### Snapshots

Tables:
- `snapshots`: `version` (int, 1, 2, ...), `created_at`, `drop_name`, `git_commit`,
  `rules_version`, `embedder` (model name + pretrained tag), `near_dup_cutoff`,
  `input_fingerprints` (JSON: SHA-256 over the nuScenes metadata JSON files of the
  included scenes, the map expansion files, the CAN files of included scenes, and the
  CAM_FRONT images used for night brightness), `tags_hash` (SHA-256 over the sorted
  canonical rows (sample_token, tag, source, detail)), `counts` (JSON summary).
- `snapshot_members`: (`version`, `sample_token`), plus `snapshot_near_duplicates`:
  (`version`, `frame_token`).
- Immutable: no update path in code; a snapshot is created once, never modified.
- Snapshot N = all samples processed so far (drop 1 ∪ ... ∪ drop N).
- Export: `snapshots/v<N>.json` manifest written to a git-ignored folder (it contains
  sample tokens only, no images); README shows an excerpt.
- **Diff**: the drop summary is computed by comparing snapshot N with N−1 (scenes,
  frames, per-tag counts, near-duplicates).

### Verify (`scenario-miner verify <version>`)

1. Check preconditions and report each: current `git_commit` and `rules_version` equal
   the snapshot's (if not: "code changed since v2 — cannot claim a rebuild", exit
   non-zero); input fingerprints recomputed and equal (if not: "inputs changed: <files>").
2. Rebuild the tags for the snapshot's samples in memory with the same code path as
   `tag`, hash them the same way, compare with `tags_hash` → "tags rebuilt: N/N
   identical".
3. Re-embed a fixed, seeded sample of 20 frames and compare with stored embeddings
   (cosine ≥ 0.999) → "embeddings checked: 20/20 within tolerance". Bit-exact is not
   promised across machines for CLIP on CPU; the tolerance is stated in the output.
4. Re-mark near-duplicates for the snapshot and compare with the stored set.

### Near-duplicates

- Pairs: consecutive keyframes of the same camera within a scene (the existing
  `frame_similarity` table).
- Owner check before fixing the cut-off: a contact sheet of ~40 pairs, 8 per similarity
  band (0.90–0.93, 0.93–0.95, 0.95–0.97, 0.97–0.99, ≥ 0.99), seeded random; the owner
  marks each pair "nothing new" (y) or "something changed" (n), same judging-file format
  as week 2 (sheets and judging file stay local). Cut-off = the lowest band edge from
  which at least 90% of judged pairs are "nothing new"; owner may overrule with a
  recorded reason. Never pick the cut-off to hit a target count.
- Marking: walk each scene+camera in time order; a frame is a near-duplicate if its
  similarity to the **last unmarked frame** is ≥ cut-off (so a long static run collapses
  to one kept frame instead of chaining). Stored per snapshot; search API gets an
  optional `hide_near_duplicates` filter (default off) and the UI a checkbox.

### Retries and fault injection

- Each task: `retries=3`, `retry_delay_seconds=[5, 10, 20]`.
- `--inject-outage`: before the index task of drop 2, the flow disables the toxiproxy
  proxy through its HTTP API and re-enables it after 12 s (so attempt 1 at t≈0 and attempt
  2 at t≈5 s fail with real connection errors, attempt 3 at t≈15 s succeeds). Output line
  says "(simulated outage)". Normal runs never touch toxiproxy.
- `--inject-outage=permanent` keeps the proxy disabled until retries are exhausted, to
  demonstrate the alert. It re-enables the proxy afterwards.
- Tasks must be safe to retry (idempotent): retried ingest/tag/index never duplicate
  rows (existing upserts / delete-then-insert per scene in one transaction).

### Alerting

- A Prefect task/flow failure hook POSTs JSON `{flow, task, drop, error, attempts,
  run_url}` to `ALERT_WEBHOOK_URL`. Default `http://alert-inbox:8600/alert`; set to a Slack
  incoming-webhook URL to post to Slack (Slack-compatible `text` field included).
- `alert-inbox` prints each alert and serves the last 20 at `GET /alerts`; the demo prints
  "alert received: ..." by reading it.
- Alert delivery failure is logged, never crashes the flow's error path.

### CLI

- `scenario-miner run-drop <drop> [--inject-outage[=permanent]]`
- `scenario-miner demo [--inject-outage]` → runs drop 1, drop 2, drop 1 again, prints the
  summaries above.
- `scenario-miner snapshots` (list), `scenario-miner verify <version>`.
- `scenario-miner reset-demo` → empties pipeline tables (scenes, samples, frames,
  annotations, tags, snapshots, ...) after a confirmation flag `--yes`, so the demo can
  start from nothing (the embedding cache is kept).

### CI for ML

New CI step (same job, after unit tests): run the flow against the synthetic fixture with
the fake embedder and an in-process fault (connection refused from a local proxy or a
stopped TCP forwarder — real socket errors, no toxiproxy service needed in CI), asserting:
2 drops processed, rerun is a no-op, a retry happened and succeeded, an exhausted-retry
run produced exactly one alert at a local test HTTP receiver, and `verify` passes.

### Testing

- Unit: drop parsing, incremental selection, per-scene tagging equals full tagging,
  tags hash is order-independent and changes when a row changes, fingerprint changes when
  an input file changes, near-duplicate marking (static run collapses to one kept frame),
  alert payload and failure hook, verify fails on changed code/rules/inputs/tags.
- Integration (real Postgres): two-drop run, rerun no-op, snapshot immutability, verify.
- Each test must be able to fail (week 2 lesson: no vacuous tests).

### Docs

- README: "Pipeline demo" section near the top (the command, recorded real output, a
  dashboard screenshot), snapshots/verify explanation, near-duplicate cut-off with the
  owner-judged numbers, roadmap updated.
- docs/design-decisions.md: Prefect + dashboard, toxiproxy fault injection, own snapshot
  tables vs DVC, verify-by-rebuild, near-duplicate cut-off by eye, incremental drops; each
  with measured numbers and a "Say it" line.

## Execution details (builder's calls, settled after the builder check)

- **Where it runs.** The pipeline runs inside Compose, as a `pipeline` service
  (`docker compose run --rm pipeline scenario-miner demo ...`), with
  `PREFECT_API_URL=http://prefect-server:4200/api`, its database URL pointing at
  `toxiproxy:5433`, and `PREFECT_UI_URL=http://localhost:4200` used to build clickable
  run links. CI runs the flow in-process (Prefect's ephemeral mode, no server) against
  the CI Postgres.
- **Code identity.** A snapshot records the git commit (informational, passed into the
  image as a build arg `GIT_COMMIT`; "unknown" when absent) and a **pipeline code
  fingerprint**: SHA-256 over the source files that affect results (ingest, CAN, map,
  geometry, tags, tagging, near-duplicates, embedder config), plus `RULES_VERSION`.
  `verify` requires the fingerprint and rules version to match; a different commit alone
  (e.g. a README edit) is reported as information, not a failure. This keeps
  `verify v2` working on interview day after doc-only commits, and still refuses when
  result-affecting code changed.
- **Partial failure and resume.** Each task selects its own pending work: ingest = the
  drop's scenes not in `scenes`; index = frames without embeddings; tag = the drop's
  scenes without `rules` tags at the current version; near-duplicates and snapshot =
  drop not yet covered by a snapshot. "0 new scenes, snapshot vN unchanged" is printed
  only when a snapshot already covers the drop. A rerun after an exhausted-retry failure
  finishes the drop.
- **Failure semantics and alerts.** A task that exhausts its retries fails the flow; the
  remaining tasks do not run. The alert is sent by the **flow-level** `on_failure` hook,
  exactly once per failed run.
- **Near-duplicate cut-off.** A value stored per snapshot (`near_dup_cutoff`), set from a
  constant; provisional 0.95 until the owner's judging, then the judged value.
  `verify` always re-marks with the snapshot's own stored cut-off, so changing the
  constant later does not break old snapshots. Similarity to the last kept frame is
  computed from the stored embeddings (not only the consecutive-pair table). Order: the
  judging contact sheet is built early; the cut-off constant is fixed before the README
  demo is recorded.
- **CI fault.** A small in-process TCP forwarder that the test pauses and resumes
  (real refused connections). The synthetic test fixture gains tiny map, CAN and image
  files so fingerprints and verify run in CI.

## Embedding cache (decided by the owner)

CPU embedding of drop 2's 1,212 frames takes several minutes, so a from-scratch demo
cannot finish in two minutes. The owner chose a **content-addressed embedding cache**:
- Key: SHA-256 of the image file bytes + embedder identity (model name + pretrained tag).
  Value: the embedding vector. Stored outside the pipeline tables (its own table or a
  file under a git-ignored, Docker-volume-backed folder), so `reset-demo` empties the
  dataset but keeps the cache.
- `index` looks up the cache before running CLIP and writes new vectors to it. The
  output always states the split, e.g. "embeddings: 1,212 (1,212 from cache, 0
  computed)". Never hidden.
- A different model or a changed image file misses the cache (the key covers both).
- `verify` re-embeds its 20-frame sample with CLIP directly, **bypassing the cache**, so
  the check is real.
- First run on a fresh machine takes minutes; the README says so.

## Decided by the owner

- Prefect, with the web dashboard (approach A).
- Snapshots in own Postgres tables with JSON manifest export (not DVC).
- Content-addressed embedding cache so repeat demos are fast; output states cache hits.
- Failure criteria: looks staged; needs code reading; a snapshot can't rebuild its
  results; retries never shown working.
- Near-duplicates are marked, never removed; output says "marked".
- Alerts when retries run out, to a local webhook or Slack; a test proves it fires.
- Re-running drop 1 prints "0 new scenes, snapshot v1 unchanged".
- Fault injection is honest if labelled; behind `--inject-outage`; outage long enough
  that two attempts fail before the third succeeds.
- The owner judges near-duplicate pairs by eye before the cut-off is fixed.

## Builder's calls (changeable)

- Drop split by sorted scene name, 5 + 5.
- Retry policy 3 retries, 5/10/20 s; outage 12 s.
- toxiproxy for the outage; pipeline-only DB route through it.
- alert-inbox as our own tiny service on port 8600.
- Embedding check in verify: 20 seeded frames, cosine ≥ 0.999.
- Near-duplicate marking against the last kept frame; cut-off rule "≥ 90% nothing new".
- Snapshot N contains all drops so far.
