# Driving Scenario Miner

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
nuScenes JSON tables ──▶ ingest ──▶ PostgreSQL   (scenes, samples, ego poses, frames, 3D boxes)
camera keyframes     ──▶ CLIP   ──▶ Weaviate     (one vector per frame, cosine HNSW)
                                        │
"cyclist at night" ──▶ CLIP text ──▶ near_vector search ──▶ FastAPI joins hits with metadata
```

| Piece | Choice | Why |
| --- | --- | --- |
| Metadata | PostgreSQL + SQLAlchemy | Joins between scenes, samples and boxes; SQL for later scenario queries |
| Vectors | Weaviate, self-provided vectors | Filtered ANN search (by camera now, by tag later); stable UUIDs from frame tokens make re-indexing an upsert |
| Embeddings | OpenCLIP ViT-B/32 | Images and text share one space, so a sentence can search frames |
| nuScenes reading | Plain JSON tables, no devkit | Ingest needs a handful of joins; this keeps the image small |
| API | FastAPI | Typed responses, OpenAPI docs at `/docs` |

## Quick start

1. Download **nuScenes mini** (free account required) from
   [nuscenes.org/download](https://www.nuscenes.org/nuscenes#download) and unpack it to
   `data/nuscenes/` so that `data/nuscenes/v1.0-mini/scene.json` exists.
2. Start the services and load the data:

```bash
python -m venv .venv && source .venv/bin/activate
make install          # package + CLIP + dev tools
make up               # PostgreSQL + Weaviate in Docker
make ingest           # metadata into PostgreSQL
make index            # CLIP embeddings into Weaviate
make serve            # API on http://localhost:8000
```

3. Search:

```bash
curl "http://localhost:8000/search?q=pedestrian+crossing+at+night&channel=CAM_FRONT&limit=5"
```

Each hit returns the scene name and description, camera, similarity score, a link to the
image, and object counts from the 3D boxes at that moment, for example
`{"vehicle": 7, "pedestrian": 3}`.

To run everything in Docker instead: `docker compose up --build`, then
`docker compose exec api scenario-miner ingest` and `... index`.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /search?q=&limit=&channel=` | Text-to-frame search, optional camera filter |
| `GET /frames/{token}/image` | The camera image for a hit |
| `GET /stats` | Row counts and how many frames are indexed |
| `GET /health` | Liveness |

## Tests

```bash
make test        # unit tests, no services needed (SQLite + in-memory vectors + a hash embedder)
make test-all    # also runs ingest → index → search against real PostgreSQL and Weaviate
```

The tests build a tiny synthetic dataset in the nuScenes table format, so they never need
the real data. CI runs both suites with PostgreSQL and Weaviate as service containers.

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
