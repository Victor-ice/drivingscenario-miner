# Driving Scenario Miner

[![CI](https://github.com/Victor-ice/drivingscenario-miner/actions/workflows/ci.yml/badge.svg)](https://github.com/Victor-ice/drivingscenario-miner/actions/workflows/ci.yml)

Find the rare driving moments an autonomous-driving model struggles with, by searching
camera footage in plain language.

End-to-end driving models fail on the long tail: a pedestrian stepping out at night, a
cut-in at an intersection, a cyclist in rain. Those moments are a tiny share of logged
driving data, so finding them is a search problem. This project ingests the
[nuScenes](https://www.nuscenes.org/) dataset, embeds every camera frame with CLIP, and
serves text-to-scenario search over the results.

> **Status: week 1 of 4.** Ingest, embeddings and search work. Scenario tagging, hard-case
> mining, dataset curation and a data ablation are next (see [Roadmap](#roadmap)).

## Architecture

```
nuScenes JSON tables ──▶ ingest ──▶ PostgreSQL   scenes, samples, frames, 3D boxes
camera keyframes     ──▶ CLIP   ──▶ pgvector     frames.embedding, 512-d, HNSW cosine index
                                        │
"cyclist at night" ──▶ CLIP text ──▶ one SQL query ──▶ FastAPI returns hits with metadata
```

| Piece | Choice | Why |
| --- | --- | --- |
| Storage | PostgreSQL 16 + pgvector | Vectors live next to the metadata: one database, and one SQL query filters by camera, ranks by similarity and joins scenes and boxes. Enough for this scale (2,424 vectors) |
| Embeddings | OpenCLIP ViT-B/32 | Images and text share one space, so a sentence can search frames |
| nuScenes reading | Plain JSON tables, no devkit | Ingest needs a handful of joins; this keeps the image small |
| API | FastAPI | Typed responses, OpenAPI docs at `/docs` |
| Runtime | Docker Compose | `db`, `api` and an optional Jupyter `notebook` service |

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
   `data/nuscenes/` so that `data/nuscenes/v1.0-mini/scene.json` exists.
3. Start the services and load the data:

   ```bash
   docker compose up -d --build
   docker compose run --rm api scenario-miner ingest   # metadata into PostgreSQL
   docker compose run --rm api scenario-miner index    # CLIP embeddings into pgvector
   ```

   On the mini split, ingest loads 10 scenes, 404 samples, 2,424 camera frames and 18,538
   boxes. Indexing all frames with CLIP on a CPU takes several minutes (model weights are
   cached in a Docker volume after the first download).

4. Search (the API is on http://localhost:8000, docs at `/docs`):

   ```bash
   curl "http://localhost:8000/search?q=pedestrian+crossing+at+night&channel=CAM_FRONT&limit=5"
   ```

   Each hit returns the scene name and description, camera, similarity score (cosine), a
   link to the image, and object counts from the 3D boxes at that moment, for example
   `{"vehicle": 21, "pedestrian": 10, ...}` (an excerpt; other object groups appear too).

Optional: explore CLIP in Jupyter with `docker compose --profile notebook up notebook`, then
open http://localhost:8888 and the
[CLIP playground notebook](notebooks/01_clip_playground.ipynb).

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /search?q=&limit=&channel=` | Text-to-frame search, `limit` 1 to 50, optional camera filter |
| `GET /frames/{token}/image` | The camera image for a hit |
| `GET /stats` | Row counts and how many frames are indexed |
| `GET /health` | Checks the database connection (503 if it is down) |

CLI: `scenario-miner ingest`, `scenario-miner index [--reindex] [--batch-size N]`,
`scenario-miner serve`.

## Search quality

A small qualitative check on nuScenes mini: 8 queries, `channel=CAM_FRONT`, top 5 hits
each, every hit judged by eye from the camera image. 40 judgements in total, by one
person, so read this as a sanity check rather than a benchmark.

| Query | Relevant in top 5 | Distinct scenes | What came back |
| --- | --- | --- | --- |
| construction zone | 5 / 5 | 1 | Excavator, barriers and workers at one intersection (scene-0061) |
| a bus | 5 / 5 | 2 | City bus and a white shuttle bus at two intersections |
| a large truck | 5 / 5 | 2 | Bucket trucks next to an articulated bus; a dump truck |
| a parking lot | 5 / 5 | 1 | Rows of parked cars in one lot (scene-0916) |
| an intersection with traffic lights | 5 / 5 | 1 | Signalised crossing, same intersection each time (scene-0553) |
| rainy street | 3 / 5 | 3 | Wet, reflective roads, mostly at night; two hits are just dark roads |
| pedestrian crossing at night | 4 / 5 night with pedestrians, 0 / 5 crossing | 1 | Night street with people on the sidewalk, nobody in the road |
| a cyclist riding a bicycle | 0 / 5 | 4 | Parked bicycles and motorcycles, a scooter rider at night, people on a crosswalk |

What this shows:

- **Scene-level concepts work.** Large, image-filling things (construction, buses, trucks,
  parking lots, intersections, night) come back right every time.
- **Small objects and actions do not.** CLIP embeds the whole frame, so a cyclist that
  covers a few hundred pixels barely moves the vector, and "crossing" (an action) loses to
  "pedestrians + night" (things in the picture). These are exactly the long-tail cases the
  project is about, which is why week 2 adds tags computed from the 3D boxes.
- **Weather is confused with lighting.** "Rainy" pulls in wet roads but also plain night
  scenes.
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
- [ ] **Week 2:** scenario tags from 3D boxes and ego motion (cut-in, pedestrian near path,
  hard braking, intersection, night, rain), VLM tags on a sample with measured accuracy,
  search UI
- [ ] **Week 3:** baseline planner and per-sample L2 error, hard-case ranking,
  near-duplicate removal, versioned dataset manifests
- [ ] **Week 4:** data ablation (random vs curated training data at equal size), results
  chart, demo video

## Data license

nuScenes is licensed under CC BY-NC-SA 4.0 for non-commercial use. No nuScenes data is
stored in this repository.
