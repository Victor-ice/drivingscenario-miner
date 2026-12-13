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
reports how those situations are spread over the data.

> **Status: week 2 of 4.** Ingest, embeddings, search, rule-based scenario tags, a coverage
> report and a Streamlit UI work. Pipeline orchestration and dataset versioning are next,
> then a curated-vs-random training data comparison (see [Roadmap](#roadmap)).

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
| Runtime | Docker Compose | `db`, `api`, `ui` and an optional Jupyter `notebook` service |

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
   grid) and a Coverage page (tag shares, tags per scene, co-occurrence, CAN coverage,
   redundancy histogram).

Optional: explore CLIP in Jupyter with `docker compose --profile notebook up notebook`, then
open http://localhost:8888 and the
[CLIP playground notebook](notebooks/01_clip_playground.ipynb).

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /search?q=&limit=&channel=&tags=` | Text-to-frame search, `limit` 1 to 50, optional camera filter, optional tag filters (all must match) |
| `GET /scenarios?tags=&limit=&channel=` | Browse moments that carry all the given tags, no text query |
| `GET /tags` | Every rule tag with its number of samples (0 if it never fired) |
| `GET /coverage` | Coverage report: tag shares, per scene, co-occurrence, CAN coverage, redundancy quantiles and histogram |
| `GET /frames/{token}/image` | The camera image for a hit |
| `GET /stats` | Row counts and how many frames are indexed |
| `GET /health` | Checks the database connection (503 if it is down) |

CLI: `scenario-miner ingest`, `scenario-miner index [--reindex] [--batch-size N]`,
`scenario-miner tag`, `scenario-miner serve`.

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
  one scene look nearly identical and fill the list. Near-duplicate removal is on the week 3
  roadmap.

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
  0.987 and 99th percentile 0.996, and 913 pairs (39%) are above 0.95. 0.95 is a provisional
  cut-off read off this distribution; nobody has yet looked at pairs on either side of it to
  check that it means "near-duplicate". Week 3 does that check when it builds near-duplicate
  removal. The distribution fits the top 5 search hits often being one scene.
- **Tags are concentrated in a few scenes:** all 16 `turning_right` hits come from one car
  park (scene-0916), all `cut_in` and `hard_braking` hits from scene-0103, and 41 of the 67
  `first_in_line` hits from scene-0553. Ten scenes cannot show how common a situation is in
  general, only that the rules find it.
- **Some tags overlap by construction:** every `first_in_line` sample is also `stopped`
  (67 / 67), and `night` (108 samples, 27%) comes from just three scenes.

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
`pgvector/pgvector:pg16` service container.

## Roadmap

- [x] **Week 1:** ingest, CLIP frame embeddings, text search API, Docker Compose, CI
- [x] **Week 2:** scenario taxonomy and 14 rule-based tags from HD map + CAN bus + 3D boxes,
  owner-judged precision, coverage and redundancy report, tag filters in search, Streamlit
  UI
- [ ] **Week 3:** orchestrated pipeline (ingest → index → tag) with retries and alerts,
  versioned dataset snapshots, near-duplicate removal
- [ ] **Week 4:** curated vs random training data at equal size, VLM tags measured against
  the rule tags, results write-up

## Data license

nuScenes is licensed under CC BY-NC-SA 4.0 for non-commercial use. No nuScenes data is
stored in this repository.
