# Driving Scenario Miner

[![CI](https://github.com/Victor-ice/drivingscenario-miner/actions/workflows/ci.yml/badge.svg)](https://github.com/Victor-ice/drivingscenario-miner/actions/workflows/ci.yml)

Find the rare driving moments an autonomous-driving model struggles with, by searching
camera footage in plain language.

End-to-end driving models fail on the long tail: a pedestrian stepping out at night, a
cut-in at an intersection, a cyclist in rain. Those moments are a tiny share of logged
driving data, so finding them is a search problem. This project ingests the
[nuScenes](https://www.nuscenes.org/) dataset, embeds every camera frame with CLIP, and
serves text-to-scenario search over the results. It also tags every moment with driving
situations (at an intersection, pedestrian in our path, cut-in, first in line at a stop
line, ...) computed from the HD map, the car's own CAN bus signals and the 3D boxes, and
reports how those situations are spread over the data. New recordings go through an
orchestrated pipeline with retries and alerts, and every dataset version is a snapshot that
can rebuild its own results.

> **Status: week 3 of 4.** Ingest, embeddings, search, rule-based scenario tags, a coverage
> report and a Streamlit UI (weeks 1–2); a Prefect pipeline over data drops with retries,
> alerts, near-duplicate marking and verifiable dataset snapshots (week 3). Next: a
> curated-vs-random training data comparison (see [Roadmap](#roadmap)).

## Pipeline demo

One command processes two drops of recordings through a Prefect flow (ingest → embed → tag →
mark near-duplicates → snapshot), with a real database outage injected in the middle:

```bash
docker compose run --rm pipeline scenario-miner demo --inject-outage
```

Run it after the [Quick start](#quick-start)'s clone and download steps; Compose starts the
database, the Prefect server, toxiproxy and the alert inbox itself. If the database already
holds data, run `scenario-miner reset-demo --yes` first (it keeps the embedding cache).

Real output on nuScenes mini (8-CPU laptop, no GPU, warm embedding cache; 69 s wall clock
including container start; Docker Compose's own container-status lines are left out):

```
drops: simulated arrival of recordings (nuScenes v1.0-mini split into 2 drops by scene name)
running drop1 ...
drop1: 5 new scenes, 1,212 frames
  embeddings: 1,212 (1,212 from cache, 0 computed)
  new tags: pedestrian_on_crosswalk +102, first_in_line +64, stopped +64, cyclist +49, at_intersection +46, pedestrian_in_path +24, turning_left +13, hard_braking +3, cut_in +2, ego_lane_change +1
  near-duplicates marked: 148
  snapshot v1 saved (code 213165d, rules-v2, ViT-B-32/laion2b_s34b_b79k)
  dashboard: http://localhost:4200/runs/flow-run/253da253-32ec-4308-9118-248244f6087d
running drop2 ...
  database route down for 12 s before index_new_frames (simulated outage)
  attempt 1 failed: database unreachable (simulated outage) - retrying in 5 s
  attempt 2 failed: database unreachable (simulated outage) - retrying in 10 s
  database route back up (simulated outage over)
  attempt 3 succeeded
drop2: 5 new scenes, 1,212 frames
  embeddings: 1,212 (1,212 from cache, 0 computed)
  new tags: night +108, at_intersection +82, stopped +42, pedestrian_on_crosswalk +38, pedestrian_in_path +28, turning_left +20, turning_right +16, first_in_line +3
  near-duplicates marked: 15
  snapshot v2 saved (code 213165d, rules-v2, ViT-B-32/laion2b_s34b_b79k)
  dashboard: http://localhost:4200/runs/flow-run/1e483182-ce1d-4d75-9044-02b6c727f0f7
running drop1 ...
drop1: 0 new scenes, snapshot v2 unchanged
```

What you are seeing:

- **Two data drops**, 5 scenes each. They are a simulation, and the first line says so:
  nuScenes mini is one download, split by scene name (see
  [Notes on the demo](#notes-on-the-demo)). Each run only ingests, embeds and tags its own
  new scenes; running drop 1 again at the end finds nothing to do.
- **A real outage, and retries that work.** The pipeline reaches the database through a
  toxiproxy proxy; `--inject-outage` switches it off for 12 s, so connections are really
  refused. Attempts 1 and 2 fail, backoff waits 5 s and 10 s, attempt 3 succeeds. The
  outage is deliberate (fault injection) and every line says "(simulated outage)".
- **Embedding cache:** every vector came from the cache, which is why the run takes about a
  minute instead of three more minutes of CLIP.
- **Near-duplicates marked:** 148 + 15 = 163 frames that are near-identical (cosine ≥ 0.99)
  to the last kept frame of the same camera are marked in the snapshot; they stay in the
  database. Drop 2 has only 15 because its one long stop is at night, where frames are
  noisier (see [Near-duplicates](#near-duplicates)).
- **Snapshots v1 and v2** each record the code fingerprint (`code 213165d`), rules version
  and embedding model; `verify` (below) rebuilds v2's tags and checks them against the
  snapshot.

![Prefect dashboard: the drop 2 run with the injected outage, all five steps completed](docs/img/prefect-dashboard.png)

The drop 2 run in the Prefect dashboard (http://localhost:4200; each summary above prints
the link to its run). The long `index_new_frames` bar is the outage: Prefect draws all
attempts of a step as one bar, and that step ran 3 times (two failed, the third
succeeded) before the other steps ran. The attempts are listed under the run's **Task
Runs** and **Logs** tabs.

### Verify a snapshot

```bash
docker compose run --rm pipeline scenario-miner verify 2
```

```
verifying snapshot v2 (drop drop2)
git commit: 70e1e39c3d08 (same as snapshot)
code fingerprint: 213165dc36c1 matches
rules version: rules-v2 matches
embedder: ViT-B-32/laion2b_s34b_b79k matches
inputs unchanged: metadata, maps, can_bus, cam_front, images
tags rebuilt: 705/705 identical
embeddings checked: 20/20 within tolerance (cosine >= 0.999)
near-duplicates re-marked: 163/163 identical (cut-off 0.99)
verify v2: OK
```

`verify` first checks that nothing that affects results has changed since the snapshot:

- the **code fingerprint**: SHA-256 over the source files that shape results (ingest, map
  and CAN readers, geometry, tag rules, near-duplicate marking, embedder);
- the rules version and the embedding model;
- SHA-256 fingerprints of the input files: metadata JSON, maps, CAN files, front-camera images
  (`cam_front`, read for night brightness) and the images of all six cameras (`images`, read
  for the embeddings and so the near-duplicate marks).

The **git commit** is only reported: a README commit changes the commit but not the results,
so it must not break `verify`. A changed tag rule changes the fingerprint, and `verify`
refuses with "code changed since v2 — cannot claim a rebuild". Then it rebuilds every tag in
memory and compares hashes. The rebuild reads the ingested database rows (ego poses and 3D
boxes) plus the raw map, CAN and image files. It does not re-ingest the nuScenes JSON: the
metadata fingerprint detects a changed JSON file, but nothing re-derives the rows from it.
It re-embeds 20 seeded frames with CLIP, bypassing the cache. Bit-identical results are not
promised for CLIP on CPU across machines, so the tolerance is printed. Last, it re-marks
near-duplicates with the snapshot's own stored cut-off.

### Snapshots

```
$ docker compose run --rm pipeline scenario-miner snapshots
version  drop   created (UTC)        scenes  frames  near-duplicates  code     git
v1       drop1  2026-12-17 02:07:20  5       1,212   148              213165d  70e1e39
v2       drop2  2026-12-17 02:07:53  10      2,424   163              213165d  70e1e39
```

Snapshot N holds every sample processed so far (drop 1 up to drop N), in Postgres tables that
the code never updates. `scenario-miner export-snapshot 2` writes a readable manifest to
`snapshots/v2.json`. The folder is git-ignored; the manifest holds tokens and hashes, no
images. An excerpt:

```
{
  "version": 2,
  "created_at": "2026-12-17T02:07:53.958244+00:00",
  "drop_name": "drop2",
  "git_commit": "70e1e39c3d08278acf42c38f70114a2886396344",
  "code_fingerprint": "213165dc36c17324c3168d0fd7bd0f62396ccf32194c69578030c4f7251097d5",
  "rules_version": "rules-v2",
  "embedder": "ViT-B-32/laion2b_s34b_b79k",
  "near_dup_cutoff": 0.99,
  "input_fingerprints": {
    "maps": "618368873098a35aa3b2631bf47ab31b26ad09fbf0d001fa09f5cdaede2b242b",
    "images": "c8d4a7fe62d85521e0176eca3000a3db53b8a07b45d7e197d75c9490fb90e878",
    "can_bus": "ac7eb7608c5281605ae59406626fcc5ca38545b87c2b52bb2135c8824bcfb214",
    "metadata": "e12a76407d0b3747e0010523f3eb45f7c374a1d8c632d0102a572ac1e4adb616",
    "cam_front": "35490607c0abd0c365541883ad82b1cd8ad2a06a6e4e08cbfa2707d77f864680"
  },
  "tags_hash": "966907bd3d1024c84b545ed17937e7caca0bb337f5cbf86878ff182e18735f76",
  "counts": {
    "tags": { "night": 108, "cut_in": 2, ... },
    "frames": 2424, "scenes": 10, "samples": 404, "tag_rows": 705,
    "embedded_frames": 2424, "near_duplicates": 163
  },
  "members": [ "00889f8a9549450aa2f32cf310a3e305", ... ],          (404 sample tokens)
  "near_duplicates": [ "0247ec5fa603476a9c9f5b8da9a422ad", ... ]   (163 frame tokens)
}
```

Week 4 trains on a named snapshot, so every result points back to its exact data.

### The alert when retries run out

```bash
docker compose run --rm pipeline scenario-miner reset-demo --yes
docker compose run --rm pipeline scenario-miner run-drop drop1 --inject-outage permanent
docker compose run --rm pipeline scenario-miner demo --inject-outage
```

Recorded in an earlier run on 2026-12-17 (`run-drop` output has not changed since):

```
running drop1 ...
  database route down until this run ends (simulated outage)
  attempt 1 failed: database unreachable (simulated outage) - retrying in 5 s
  attempt 2 failed: database unreachable (simulated outage) - retrying in 10 s
  attempt 3 failed: database unreachable (simulated outage) - retrying in 20 s
  attempt 4 failed: database unreachable (simulated outage) - no retries left
  database route back up (simulated outage over)
drop1: run failed - database unreachable (simulated outage)
  dashboard: http://localhost:4200/runs/flow-run/0b574255-1e2d-409f-8594-b868fab27502
alert received: Pipeline failure: flow process_drop, task index_new_frames on drop1 failed after 4 attempts: database unreachable (simulated outage): connection failed: connection to server at "172.19.0.5", port 5433 failed: Connection refused. Run: http://localhost:4200/runs/flow-run/0b574255-1e2d-409f-8594-b868fab27502
```

When a task exhausts its retries, the flow's failure hook posts one alert to a webhook. By
default that is the local `alert-inbox` service; set `ALERT_WEBHOOK_URL` to a Slack incoming
webhook to post to Slack instead. The CLI reads the alert back from the inbox, so the line
above is what the inbox received. A test proves it fires. Use this order because an outage is
only injected into a drop that still has work to do. A drop already covered by a snapshot is
a no-op, and the CLI says so: "no outage injected: drop1 is already covered by snapshot vN
(run scenario-miner reset-demo --yes to start over)". The demo after the failed run finishes
drop 1 normally (the failed run had ingested it but not embedded it), and prints the same
output as above.

### Notes on the demo

- **Cache.** The first run on a fresh machine also embeds all 2,424 frames with CLIP; filling
  the cache took 3 min 0 s on the same laptop. After that, vectors come from a cache keyed by the
  SHA-256 of the image bytes plus the model name. The `embeddings:` line always says how
  many vectors came from the cache and how many were computed. `reset-demo` empties the
  dataset but keeps the cache.
- **Drops are a simulated arrival of recordings**, and the demo's first line says so.
  nuScenes mini is one download; `drops.toml` splits its 10 scenes, sorted by name, into two
  drops of 5. The sort happens to put all three night scenes in drop 2 (hence `night +108`
  there); the split was not chosen for effect.
- **Why the last line says v2.** Running drop 1 twice in a row prints "0 new scenes,
  snapshot v1 unchanged"; the CLI tests pin that line, but it is not part of the recorded
  run. In the demo, drop 1 is rerun after drop 2, and the latest snapshot that covers it is
  v2 (which contains drops 1 and 2), so the truthful line says v2. No new snapshot is made
  either way.
- **Near-duplicate cut-off 0.99**, chosen by the owner after judging pairs by eye; no
  similarity band met the planned 90% rule (see [Near-duplicates](#near-duplicates)).

## Architecture

```
nuScenes JSON tables ──▶ ingest ──▶ PostgreSQL   scenes, samples, frames, 3D boxes
camera keyframes     ──▶ CLIP   ──▶ pgvector     frames.embedding, 512-d, HNSW cosine index

HD map (expansion) ─┐
CAN bus signals ────┤
3D boxes, ego pose ─┼─▶ tag (14 rules) ──▶ tags + ego_states tables
CAM_FRONT images ───┘
                                        │
"bus" + at_intersection ──▶ one SQL query ──▶ FastAPI: /search, /scenarios, /coverage
                                                        ▲
                                     Streamlit UI ──────┘  (Search and Coverage pages)

drops.toml ──▶ Prefect flow process_drop: ingest → index → tag → near-duplicates → snapshot
                 each task: 3 retries, backoff 5 / 10 / 20 s; retries exhausted ──▶ alert webhook
pipeline ──▶ toxiproxy ──▶ PostgreSQL     (the outage switch; api and ui connect directly)
```

| Piece | Choice | Why |
| --- | --- | --- |
| Storage | PostgreSQL 16 + pgvector | Vectors live next to the metadata: one database, and one SQL query filters by camera, ranks by similarity and joins scenes and boxes. Enough for this scale (2,424 vectors) |
| Embeddings | OpenCLIP ViT-B/32 | Images and text share one space, so a sentence can search frames |
| nuScenes reading | Plain JSON tables, no devkit | Ingest needs a handful of joins; this keeps the image small |
| Map and vehicle signals | nuScenes map expansion + CAN bus expansion, read with Shapely and NumPy | Lanes, junctions, crosswalks and stop lines as polygons; speed, yaw rate, brake and turn signals from the car itself |
| Scenario tags | 14 short rules in Python, one row per (sample, tag) | Deterministic and explainable line by line; each row keeps the numbers that fired it |
| API | FastAPI | Typed responses, OpenAPI docs at `/docs` |
| UI | Streamlit | Search and Coverage pages; it calls only the API, never the database |
| Orchestration | Prefect 3 with its server and dashboard | Retries with backoff, failure hooks and run history built in; lighter than Airflow for one machine |
| Dataset versions | Own snapshot tables in Postgres + JSON manifest | The dataset is rows, not files, so it is versioned where it lives (DVC would version dumps) |
| Fault injection | toxiproxy between the pipeline and Postgres | A real refused connection, not an exception raised in our own code |
| Runtime | Docker Compose | `db`, `api`, `ui`, `prefect-server`, `toxiproxy`, `alert-inbox`, the `pipeline` runner and an optional Jupyter `notebook` service |

Ingest is idempotent, and `index` only embeds frames that have no vector yet. The reasoning
behind each choice, with alternatives and trade-offs, is in
[docs/design-decisions.md](docs/design-decisions.md).

## Quick start

Requires Docker.

1. Clone the repo:

   ```bash
   git clone https://github.com/Victor-ice/drivingscenario-miner.git
   cd drivingscenario-miner
   ```

2. Download **nuScenes mini** (free account required) from
   [nuscenes.org/download](https://www.nuscenes.org/nuscenes#download) and unpack it to
   `data/nuscenes/` so that `data/nuscenes/v1.0-mini/scene.json` exists. For the scenario
   tags, also download the **map expansion (v1.3)** and the **CAN bus expansion** from the
   same page, so that `data/nuscenes/maps/expansion/boston-seaport.json` and
   `data/nuscenes/can_bus/scene-0061_pose.json` exist. Without them the map-based or
   CAN-based tags are skipped (nothing crashes).
3. Start the services and load the data:

   ```bash
   docker compose up -d --build
   docker compose run --rm api scenario-miner ingest   # metadata into PostgreSQL
   docker compose run --rm api scenario-miner index    # CLIP embeddings into pgvector
   docker compose run --rm api scenario-miner tag      # scenario tags (rules), ego states
   ```

   On the mini split, ingest loads 10 scenes, 404 samples, 2,424 camera frames and 18,538
   boxes. Indexing all frames with CLIP on a CPU takes several minutes (model weights are
   cached in a Docker volume after the first download). `tag` takes under a minute and can
   be re-run at any time; it replaces the previous rule tags.

4. Search (the API is on http://localhost:8000, docs at `/docs`):

   ```bash
   curl "http://localhost:8000/search?q=pedestrian+crossing+at+night&channel=CAM_FRONT&limit=5"
   ```

   Each hit returns the scene name and description, camera, similarity score (cosine), a
   link to the image, and object counts from the 3D boxes at that moment, for example
   `{"vehicle": 21, "pedestrian": 10, ...}` (an excerpt; other object groups appear too).
   Add `&tags=at_intersection` (repeatable) to keep only moments that carry those tags.

5. Open the UI at http://localhost:8501: a Search page (text, camera and tag filters, image
   grid, and a checkbox to hide near-duplicates) and a Coverage page (tag shares, tags per
   scene, co-occurrence, CAN coverage, redundancy histogram).

Optional: explore CLIP in Jupyter with `docker compose --profile notebook up notebook`, then
open http://localhost:8888 and the
[CLIP playground notebook](notebooks/01_clip_playground.ipynb).

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /search?q=&limit=&channel=&tags=&hide_near_duplicates=` | Text-to-frame search, `limit` 1 to 50, optional camera filter, optional tag filters (all must match), optionally hiding frames marked as near-duplicates in the latest snapshot |
| `GET /scenarios?tags=&limit=&channel=&hide_near_duplicates=` | Browse moments that carry all the given tags, no text query |
| `GET /tags` | Every rule tag with its number of samples (0 if it never fired) |
| `GET /coverage` | Coverage report: tag shares, per scene, co-occurrence, CAN coverage, redundancy quantiles and histogram, latest snapshot's near-duplicate count and cut-off |
| `GET /frames/{token}/image` | The camera image for a hit |
| `GET /stats` | Row counts and how many frames are indexed |
| `GET /health` | Checks the database connection (503 if it is down) |

CLI: `scenario-miner ingest`, `scenario-miner index [--reindex] [--batch-size N]`,
`scenario-miner tag`, `scenario-miner serve`; for the pipeline, `run-drop <drop>
[--inject-outage short|permanent]`, `demo [--inject-outage]`, `snapshots`, `verify <version>`,
`export-snapshot <version>` and `reset-demo --yes`.

## Search quality

A small qualitative check on nuScenes mini: 8 queries, `channel=CAM_FRONT`, top 5 hits
each (40 hits), every hit judged by eye from the camera image by the project owner. The
night query got two answers per hit. This is a sanity check on a small sample, not a
benchmark.

| Query | Relevant in top 5 | Distinct scenes | What came back |
| --- | --- | --- | --- |
| construction zone | 5 / 5 | 1 | Excavator, barriers and workers at one intersection (scene-0061) |
| a bus | 3 / 5 | 2 | A city bus at one intersection (scene-0757); the two scene-0553 hits show a white shuttle van, judged not a bus |
| a large truck | 5 / 5 | 2 | Bucket trucks next to an articulated bus; a dump truck |
| a parking lot | 5 / 5 | 1 | Rows of parked cars in one lot (scene-0916) |
| an intersection with traffic lights | 5 / 5 | 1 | Signalised crossing, same intersection each time (scene-0553) |
| rainy street | 0 / 5 | 3 | Dark night roads and one grey day; none judged wet or rainy |
| pedestrian crossing at night | 3 / 5 night with pedestrians, 0 / 5 crossing | 1 | Night street with people on the sidewalk, nobody in the road |
| a cyclist riding a bicycle | 0 / 5 | 4 | Parked bicycles and motorcycles, a scooter rider at night, people on a crosswalk |

What this shows:

- **Scene-level concepts mostly work.** Large, image-filling things (construction, trucks,
  parking lots, intersections) came back right 5 / 5; "a bus" 3 / 5, where CLIP took a
  white shuttle van for a bus.
- **Small objects and actions do not.** CLIP embeds the whole frame, so a cyclist that
  covers a few hundred pixels barely moves the vector, and "crossing" (an action) loses to
  "pedestrians + night" (things in the picture). These are exactly the long-tail cases the
  project is about, which is why week 2 adds tags computed from the 3D boxes.
- **Weather is confused with lighting.** "Rainy street" returned dark night roads and a
  grey day, none of them wet (0 / 5).
- **The top 5 is often one scene.** Keyframes are 0.5 s apart, so neighbouring frames of
  one scene look similar and fill the list. Week 3's near-duplicate marking does **not** fix
  this: at the 0.99 cut-off it only collapses long standstills, and only 6 of 404 front-camera
  frames are marked. A one-scene top 5 needs per-scene diversity in the ranking, which is
  future work.

Scores are cosine similarity, between about 0.22 and 0.34 here. They are low and close
together, as is usual for CLIP, so read them as a ranking, not a confidence. The nuScenes
scene descriptions are not used by search; they were only used to sanity-check the hits.

**Camera filter and the HNSW index.** pgvector's HNSW index applies `WHERE` filters after
the index scan, so a filtered query can silently return fewer rows than `LIMIT`. Search sets
`hnsw.iterative_scan = strict_order`, which keeps the scan going until enough rows pass the
filter. Forcing the HNSW plan in psql, `channel = 'CAM_FRONT' ... LIMIT 50` returned 14 rows
with iterative scan off and 50 with it on. At the mini split's size the planner usually
prefers the `channel` B-tree index plus an exact sort instead, which is also correct; the
setting matters once the table is large enough for HNSW to win.

## Scenario tags

`scenario-miner tag` gives every sample (one moment, every 0.5 s) zero or more of 14 tags.
Each tag is a short rule that joins the HD map, the ego car's CAN signals and the labelled 3D
boxes, in the car's own frame (x forward, y left, metres). Every rule, threshold and known
limit is written down in [docs/taxonomy.md](docs/taxonomy.md); every tag row stores the
numbers that fired it.

**How precision was measured.** `scripts/contact_sheets.py` draws up to 10 random hits per
tag (all 18 for `cut_in`) as labelled front-camera images; the sheets are generated locally
and stay out of git (nuScenes images are CC BY-NC-SA), only the numbers are committed. The
project owner judged all 125 hits by eye: right, wrong, or "can't tell from the image"
(left out). An AI model judged the same hits as a second judge. For 13 of the 14 tags it
judged blind, without seeing the owner's answers; on those, where both gave a yes/no answer,
they agreed on 71 of 85 (84%) before any discussion. For `at_intersection` the model saw the
owner's first answers before judging, so those pairs are not independent (2 of 9 agreed;
73 of 94 over all 14 tags). The owner then re-checked every disagreement; the table shows
the owner's final labels, which are the owner's own judgement. The CAN-based tags (stopped,
turning, hard braking) were judged from camera images, which cannot show a speed, yaw rate
or deceleration: for them "correct" means the images are consistent with the tag. Samples
are small, so read each number as a rough estimate. Recall is not measured (there is no
ground truth for what the rules miss).

| Tag | What it means | Hits on mini (of 404) | Judged correct (owner) |
| --- | --- | --- | --- |
| at_intersection | ego near or in a junction (see below) | 128 | 1 / 10 |
| pedestrian_in_path | pedestrian ahead of our bumper, within 20 m, ±2.5 m | 52 | 9 / 10 (fixed, see below) |
| pedestrian_on_crosswalk | pedestrian on a marked crosswalk within 30 m | 140 | 2 / 2 (8 can't tell) |
| cyclist | person riding a bicycle within 30 m | 49 | 1 / 1 (9 can't tell) |
| stopped | speed under 0.5 m/s | 106 | 9 / 9 |
| turning_left | yaw rate ≥ 0.1 rad/s left while moving | 33 | 10 / 10 |
| turning_right | same, to the right | 16 | 9 / 9 |
| hard_braking | deceleration ≥ 3 m/s² with the brake pressed | 3 | 3 / 3 |
| rain | scene description says it rains | 0 | 0 / 10 (fixed: 40 → 0) |
| ego_lane_change | we moved into a neighbouring lane | 1 | 1 / 1 |
| cut_in | another vehicle moved into our lane ahead | 2 | 2 / 18 (fixed: 18 → 2) |
| first_in_line | stopped at a stop line, no vehicle in between (see below) | 67 | 10 / 10 |
| congestion | slow, with 3+ vehicles ahead going our way | 0 | 0 / 3 (fixed: 3 → 0) |
| night | front camera mean brightness below 90 | 108 | 10 / 10 |

**What the judging changed.** Four rules had wrong hits with one shared cause in their
numbers, and each was changed once; the tag rows' version went from `rules-v1` (judged) to
`rules-v2` (after the fixes). Precision was not re-judged after a fix; the counts
below are what each fix does to the judged sample.

- `cut_in` (2 / 18): the 16 wrong hits were crossing or oncoming traffic driving through our
  lane, 42° to 156° off our heading; the two real cut-ins were 18° and 27° off. The rule now
  requires the other vehicle's heading within 30° of ours: it removes all 16 wrong hits and
  keeps both correct ones (18 → 2 hits on mini).
- `congestion` (0 / 3): all three hits counted oncoming cars at a junction, two of them
  beside us. It now counts only vehicles ahead of our front bumper going our way, which
  removes all three. 0 hits is the honest result on mini; the rule was not loosened to get
  hits back.
- `rain` (0 / 10): every hit was the one scene described "Night, after rain", a wet road but
  no rain. "After rain" no longer counts; no mini scene has falling rain, so 0 hits.
- `pedestrian_in_path` (9 / 10): the wrong hit was a pedestrian 0.4 m ahead of the rear axle,
  i.e. beside the car. The corridor now starts at the front bumper (3.5 m ahead of the rear
  axle): it removes that hit and keeps all 9 correct ones (53 → 52).
- `at_intersection` (1 / 10) is **not** fixed: 6 of the 9 wrong hits are one stopped position
  at a junction mouth that the map itself puts inside the intersection, and no map or motion
  number separates the wrong hits from the right one. On mini it means "near or in a
  junction"; the limit is documented rather than patched with a threshold that would only fit
  these samples.

**What the judging could not test.** `first_in_line` was right on 10 of 10, but its "no
vehicle between us and the stop line" check never decided anything on mini. Every stopped
sample with a stop line ahead has the line 1.4 to 4.27 m ahead of the rear axle, inside the
car or at most about 1 m past its front bumper (nuScenes stop lines are areas the car stands on), so there is no room for
another car and the check rejected 0 of 106 stopped samples. The 10 / 10 confirms "stopped
at a stop line"; the queue check is covered by unit tests only, and mini never has our car
stopped second in line.

### Coverage

Facts from `GET /coverage` on mini (also on the UI's Coverage page, which also lists the
tags with no hits, `rain` and `congestion`, and draws the similarity histogram):

- **CAN data covers all 404 samples**, so no CAN-based tag is missing for lack of signals.
- **Neighbouring frames are very similar to CLIP:** over 2,364 pairs of consecutive
  keyframes from the same camera, the cosine similarity has median 0.933, 90th percentile
  0.987 and 99th percentile 0.996, and 913 pairs (39%) are above 0.95. The coverage report
  still counts pairs above 0.95 as a fixed reference line (week 2's provisional value), but
  frames are **marked** as near-duplicates at **0.99**, the owner-judged cut-off (see
  [Near-duplicates](#near-duplicates)); 170 pairs (7%) are at or above 0.99. The
  distribution fits the top 5 search hits often being one scene.
- **Tags are concentrated in a few scenes:** all 16 `turning_right` hits come from one car
  park (scene-0916), all `cut_in` and `hard_braking` hits from scene-0103, and 41 of the 67
  `first_in_line` hits from scene-0553. Ten scenes cannot show how common a situation is in
  general, only that the rules find it.
- **Some tags overlap by construction:** every `first_in_line` sample is also `stopped`
  (67 / 67), and `night` (108 samples, 27%) comes from just three scenes.

## Near-duplicates

Consecutive keyframes (0.5 s apart) of one camera often show nothing new. The pipeline walks
each scene and camera in time order and **marks** a frame as a near-duplicate when its CLIP
cosine similarity to the **last kept** frame is at or above the cut-off, so a long still
stretch collapses to one kept frame instead of chaining. Marked frames stay in the database;
each snapshot stores its marks and its cut-off, and search can hide them
(`hide_near_duplicates=true`, a checkbox in the UI). With the cut-off at 0.99, 163 of 2,424
frames are marked (774 were marked at the old provisional 0.95).

**What 0.99 actually marks: long standstills.** All 163 marks come from three scenes where
the car stands still: scene-0553 (108), scene-0757 (40) and scene-1100 (15). They are mostly
side and rear cameras; only 6 are front-camera frames. Drop 2's only long stop is
scene-1100, at night. Night frames are noisier: while stopped, the median cosine between
consecutive frames there is 0.974, against 0.989 in scene-0553, so fewer pairs reach 0.99.
Hiding near-duplicates therefore thins out standstills; it does not stop one scene from
filling the top 5 of a search, which needs per-scene result diversity (future work).

**How the cut-off was chosen.** `scripts/near_dup_sheets.py` drew 8 random consecutive pairs
per similarity band as side-by-side images (kept local, like all nuScenes images). The owner
judged each pair: does frame B show anything new compared with A? The rule set in advance:
the cut-off is the lowest band edge from which every band has at least 90% "nothing new".

| Similarity band | "Nothing new" (owner) |
| --- | --- |
| 0.90–0.93 | 2 / 7 (1 can't tell) |
| 0.93–0.95 | 6 / 8 |
| 0.95–0.97 | 7 / 8 |
| 0.97–0.99 | 5 / 8 |
| 0.99–1.00 | 7 / 8 |

**No band met the 90% rule.** The owner chose the closest band, 0.99 and above, at 7 / 8
(88%). This is recorded as the owner's choice, not as the rule's result. The honest finding
is that whole-image CLIP similarity is a **weak near-duplicate signal**: the shares do not
rise steadily with similarity (5 / 8 at 0.97–0.99, lower than 7 / 8 at 0.95–0.97). The
likely reason is the one search showed in week 1: a small change, such as a pedestrian
stepping out, barely moves a vector that describes the whole frame. Eight pairs per band is
also a small sample, so each share is a rough estimate.

An AI model judged the same 40 pairs blind as a second judge. On the first pass they agreed
on 25 of 40: the owner had counted any visible change as "something changed", while the
model asked whether B adds anything for training. The owner then re-judged every pair with
the training question. Most of the owner's changes moved to the model's answer, but not all:
at least 4 pairs that both had first called "something changed" became "nothing new" for
the owner while the model kept "something changed". Agreement went from 25 of 40 to 32 of 39.
The table shows the owner's final answers.

## Tests

```bash
docker compose run --rm api pytest    # real PostgreSQL + pgvector, HashEmbedder
docker compose run --rm api ruff check .
docker compose run --rm api pytest -m clip   # optional: needs the real CLIP weights
```

Tests run against a real PostgreSQL with pgvector (a `scenario_miner_test` database on the
compose `db` service); there is no SQLite or in-memory vector stand-in. They build a tiny
synthetic dataset in the nuScenes table format and use a deterministic `HashEmbedder`, so
they need neither the real data nor CLIP weights. CI
([workflow](.github/workflows/ci.yml)) runs lint and tests on every push with a
`pgvector/pgvector:pg16` service container. A separate CI step runs the Prefect pipeline end
to end on the synthetic data: two drops, a rerun that does nothing, an outage through a small
in-process TCP forwarder (real refused connections, no toxiproxy needed) with two failed
attempts and a recovery, and a run that exhausts its retries and sends exactly one alert to a
local test receiver. The same step verifies both snapshots the flow made. `verify` is also
tested on its own, including refusals when code, rules, inputs (a non-front camera image
included) or tags change.

## Roadmap

- [x] **Week 1:** ingest, CLIP frame embeddings, text search API, Docker Compose, CI
- [x] **Week 2:** scenario taxonomy and 14 rule-based tags from HD map + CAN bus + 3D boxes,
  owner-judged precision, coverage and redundancy report, tag filters in search, Streamlit
  UI
- [x] **Week 3:** Prefect pipeline over data drops (ingest → index → tag → near-duplicates →
  snapshot) with retries, fault injection and alerts; verifiable dataset snapshots;
  embedding cache; near-duplicates marked at an owner-judged cut-off; pipeline in CI
- [ ] **Week 4:** curated vs random training data at equal size, VLM tags measured against
  the rule tags, results write-up

## Data license

nuScenes is licensed under CC BY-NC-SA 4.0 for non-commercial use. No nuScenes data is
stored in this repository.
