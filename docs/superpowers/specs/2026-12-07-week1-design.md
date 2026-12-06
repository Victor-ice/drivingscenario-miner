# Driving Scenario Miner — Week 1 Design

Date: 2026-12-07
Status: draft, awaiting approval

## Intent

Build the week 1 system that the README describes: search nuScenes camera frames with
plain-language text ("pedestrian crossing at night") and get back matching frames with
scene context and object counts.

Why: this is a portfolio project for job applications (autonomous driving / ML data
infrastructure). The owner must be able to explain and defend every part in an interview,
so the build is also a learning path. Background: Python and Docker basics, prior Weaviate
use, many RAG projects (so embeddings and vector search are familiar). New to the owner:
CLIP (images and text in one embedding space), the nuScenes data model, and parts of the
Docker and CI setup.

## Goals

- `docker compose up` starts the database and API. Two commands load the data
  (`ingest`, `index`). After that, `GET /search` works.
- The search results are good enough for a demo on nuScenes mini (10 scenes, 404 samples,
  about 2,400 camera keyframes).
- Tests run locally in Docker and in GitHub Actions on every push.
- The repo is public on the owner's GitHub, and the README matches what actually exists.

## Non-goals (week 1)

- Scenario tags, hard-case mining, dataset curation, ablation (weeks 2–4).
- A web UI (week 2).
- The full nuScenes dataset, GPU support, auth, deployment to the cloud.

## Anti-goals

- A README that claims more than the repo does.
- Committing any nuScenes data (license: CC BY-NC-SA 4.0, non-commercial; the data stays
  out of git).

## Constraints

- Windows 11 host, Docker Desktop, no `make`. Everything runs through `docker compose`.
- CPU only. CLIP ViT-B/32 on CPU embeds ~2,400 images in a few minutes. That's fine.
- nuScenes mini must be downloaded manually (free account) into `data/nuscenes/`.
- GitHub CLI isn't installed. The repo gets created on github.com and pushed with git.

## Approaches considered

| Approach | Trade-off |
| --- | --- |
| A. PostgreSQL + Weaviate (README's original design) | Dedicated vector DB, but two services and two stores to keep in sync |
| **B. PostgreSQL + pgvector (chosen)** | One database. Search is one SQL query that filters by camera and joins metadata |

**Chosen: B.** The owner picked it. They already know Weaviate, so choosing pgvector on
purpose (it's enough at this scale and simpler to run) is a decision they can defend. The
README's architecture table gets updated to match.

## Architecture

```
nuScenes JSON tables ──▶ ingest ──▶ PostgreSQL tables (scenes, samples, frames, annotations)
camera keyframes     ──▶ index  ──▶ frames.embedding  (pgvector, 512-d, HNSW cosine index)
                                           │
"cyclist at night" ──▶ CLIP text encoder ──▶ one SQL query: nearest frames + metadata
                                           │
                                   FastAPI /search
```

### Services (docker-compose.yml)

- `db`: image `pgvector/pgvector:pg16`, named volume for its data, health check.
- `api`: built from the repo's `Dockerfile` (Python 3.12 slim, CPU-only PyTorch). Mounts
  `./data` read-only at `/app/data`. Exposes port 8000. Waits for `db` to be healthy.
  The same image runs the CLI (`ingest`, `index`) and the tests.
- A named volume caches the CLIP model weights so they download only once.

### Database schema (SQLAlchemy models)

| Table | Columns (main ones) | Source |
| --- | --- | --- |
| `scenes` | token (PK), name, description, location, n_samples | scene.json, log.json |
| `samples` | token (PK), scene_token (FK), timestamp, ego x/y/z | sample.json, ego_pose.json (through the LIDAR_TOP keyframe) |
| `frames` | token (PK), sample_token (FK), channel, filename, timestamp, width, height, `embedding vector(512)` nullable | sample_data.json keyframes, camera channels only |
| `annotations` | token (PK), sample_token (FK), category, category_group | sample_annotation.json → instance.json → category.json |

- `category_group` is the first part of the nuScenes category name (`vehicle.car` →
  `vehicle`), except `human.*` → `pedestrian`. This gives the README's
  `{"vehicle": 7, "pedestrian": 3}` counts.
- Index: `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)`, plus a btree on
  `frames.channel`.
- The tables are created by `Base.metadata.create_all` plus `CREATE EXTENSION IF NOT
  EXISTS vector`. There's no migration tool in week 1. Builder's call: add Alembic later if
  the schema starts changing.

### Pipeline steps

1. **ingest** (`scenario-miner ingest`): reads the JSON tables with the standard `json`
   module (no nuScenes devkit), joins them in Python dicts, and upserts rows
   (`INSERT ... ON CONFLICT (token) DO UPDATE`), so rerunning it is safe.
2. **index** (`scenario-miner index`): selects frames with `embedding IS NULL`, loads the
   images in batches (32), runs the CLIP image encoder, L2-normalises the vectors, and
   writes them back. Rerunning it only fills in what's missing. `--reindex` clears and
   redoes everything.
3. **serve** (`scenario-miner serve`): runs uvicorn.

### Embedder

- An `Embedder` interface with two methods: `embed_images(paths) -> np.ndarray` and
  `embed_text(str) -> np.ndarray`. Both return L2-normalised 512-d float32 vectors.
- `ClipEmbedder`: OpenCLIP `ViT-B-32`, pretrained `laion2b_s34b_b79k`, CPU, `torch.no_grad()`.
- `HashEmbedder` (tests only): a fixed vector derived from a hash of the input, so tests
  don't download a 600 MB model. It doesn't understand meaning. It only proves the
  plumbing works.
- The embedder is picked by config (`EMBEDDER=clip|hash`).

### API (FastAPI)

| Endpoint | Behaviour |
| --- | --- |
| `GET /search?q=&limit=10&channel=` | Embeds `q`, then one SQL query: `ORDER BY embedding <=> :qvec LIMIT :limit`, optional `channel` filter, joined to scenes and annotation counts. `limit` 1–50. Unknown channel → 422. |
| `GET /frames/{token}/image` | Streams the JPEG from the data folder. 404 if the frame is unknown. |
| `GET /stats` | Row counts per table, plus the number of frames with an embedding. |
| `GET /health` | `{"status": "ok"}` plus a DB ping. |

Search hit shape (Pydantic):
`{frame_token, scene_name, scene_description, channel, timestamp, score, image_url, object_counts}`,
where `score = 1 - cosine_distance`.

### Configuration

Environment variables, read with `pydantic-settings`: `DATABASE_URL`, `NUSCENES_ROOT`
(default `/app/data/nuscenes`), `NUSCENES_VERSION` (default `v1.0-mini`), `EMBEDDER`.
A committed `.env.example` holds the defaults. The real `.env` is gitignored.

### Code layout

```
src/scenario_miner/
  config.py      settings
  db.py          engine, session, models
  nuscenes.py    read + join JSON tables → plain dataclasses
  ingest.py      write those into PostgreSQL
  embedder.py    Embedder, ClipEmbedder, HashEmbedder
  index.py       embed frames, store vectors
  search.py      the search SQL query
  api.py         FastAPI app
  cli.py         typer CLI: ingest / index / serve
tests/
  fixtures.py    builds a tiny synthetic nuScenes dataset (JSON + small images) in a temp dir
  test_nuscenes.py, test_ingest.py, test_index.py, test_search.py, test_api.py
notebooks/
  01_clip_playground.ipynb   learning step: text ↔ image similarity by hand
```

### Testing

- `pytest`, run inside the `api` container against a separate `scenario_miner_test`
  database on the same Postgres. There's no SQLite path, because SQLite can't do pgvector
  queries. This differs from the README, which gets updated.
- The synthetic fixture: 2 scenes, a few samples, 2 cameras, a few annotations, and tiny
  generated JPEGs. Tests cover the JSON joins, the category grouping, ingest idempotency,
  index filling only missing embeddings, search ordering and the channel filter (using
  `HashEmbedder`), and the API status codes.
- One optional test (`-m clip`, skipped by default and in CI) checks that real CLIP ranks
  "a photo of a red square" closest to a red image.

### CI (GitHub Actions)

On every push and PR: check out the code, set up Python 3.12, install the CPU-only
requirements, start a `pgvector/pgvector:pg16` service container, run `ruff check` and
`pytest`.

## Learning path (how we build it)

Each step: I explain the idea, we build it in small pieces, the owner writes one marked
part themselves ("your turn"), and we run the tests together before moving on.
Explanations focus on what's new (CLIP, nuScenes, Docker/CI) and skip vector-search
basics the owner already knows from RAG work.

0. Repo setup: git init, `.gitignore`, first commit, push to GitHub.
1. CLIP playground notebook: embed a few images and sentences, look at the similarities,
   and compare with text-only RAG embeddings. *Your turn: try your own prompts and find
   where CLIP gets it wrong.*
2. Docker Compose with Postgres + pgvector. *Your turn: connect with psql and run a
   vector distance query by hand.*
3. Reading nuScenes JSON plus the synthetic test fixture. *Your turn: the category grouping
   function and its test.*
4. SQLAlchemy models plus ingest. *Your turn: the idempotency test.*
5. Indexing. *Your turn: the batching loop.*
6. Search query plus API. *Your turn: the channel filter.*
7. CI workflow, README update, push.

## Decided by the owner

- Build week 1 only. Keep the project on GitHub, run it with Docker, and learn while building.
- PostgreSQL + pgvector instead of Weaviate.

## Builder's calls (changeable)

- Python 3.12 in Docker; typer for the CLI; ruff for linting.
- CLIP checkpoint `laion2b_s34b_b79k`.
- No Alembic in week 1.
- Tests use real Postgres, not SQLite.
- The README's `make` commands get replaced by `docker compose` commands.
- The test database is created by an init script mounted into the `db` container
  (`docker/initdb/01-test-db.sql`), so `docker compose up` sets up both databases.
- The CLIP notebook runs in the same Docker image through a `notebook` Compose profile
  (Jupyter on port 8888), so the host's Python 3.13 isn't involved.
- GitHub repo name: `driving-scenario-miner`, public.
