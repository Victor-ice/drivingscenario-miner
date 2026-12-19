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
can rebuild its own results. Last, it tests whether curated training data beats random
data for a small driving model (every fit tracked in MLflow), and measures a local
vision-language model's tags against the rules and my own judgements.

## Results at a glance

All numbers are measured on nuScenes mini (10 scenes, 404 moments, 2,424 camera frames);
each links to a page with the full output and its limits.

| Area | Result |
| --- | --- |
| [Search](docs/search-quality.md) | CLIP text search over every camera frame. Scene-level concepts work (construction, trucks, parking lots: 5 / 5 relevant in the top 5); small objects and actions do not ("a cyclist riding a bicycle": 0 / 5), which is why the tags below exist. |
| [Scenario tags](docs/scenario-tags.md) | 14 tags computed from the HD map, CAN bus and 3D boxes. I judged 125 hits by eye: of the tags with 9–10 judged hits, six were right on 9 / 10 or better, four broken rules were found and fixed (`cut_in` was right on only 2 of 18), and `at_intersection` (1 / 10) is a documented limit. |
| [Pipeline](docs/pipeline.md) | One Prefect command processes two data drops with a real database outage injected: two failed attempts, success on the third, an alert when retries run out. Each drop saves a snapshot that `verify` rebuilds exactly (705 / 705 tags). |
| [Near-duplicates](docs/near-duplicates.md) | Cut-off 0.99, chosen from 40 frame pairs I judged by eye; no band met the rule fixed in advance, so the cautious setting won. |
| [Training data](docs/training-experiment.md) | Pre-registered curated vs random training data (5 scene folds × 20 seeds): random 0.60, curated 0.58 balanced accuracy, difference −0.022 (95% interval −0.039 … −0.006), so **random was better at this data size**. Speed and turn rate alone scored 0.61: the picture added nothing measurable. |
| [VLM tags](docs/vlm-tags.md) | A local 0.8B vision-language model on a 4 GB GPU tagged all 404 front pictures. On 40 pictures where it and the rules disagree, judged by me, the **rules were right 29 times and the VLM 11**. |
| [MLOps](docs/training-experiment.md) | Every fit is tracked in MLflow; the registered model records its snapshot, its exact 400 training frames, its seed and code fingerprints. CI runs the unit tests, the pipeline with an outage, and the training flow on small test data. |

![Search UI: the query "construction zone" returns five frames of scene-0061, each with its camera, CLIP score, scenario tags and object counts](docs/img/search-ui.png)

*The Streamlit search page for "construction zone": each hit shows its scene, camera, CLIP
score, scenario tags and labelled object counts. Camera images from
[nuScenes](https://www.nuscenes.org/) (© Motional), CC BY-NC-SA 4.0.*

## Try the demos

Each command below runs on nuScenes mini after the [Quick start](#quick-start). The outputs
are excerpts of real runs; the full outputs and what they mean are on the linked pages.

**Pipeline: two data drops and a real database outage** ([details](docs/pipeline.md))

```bash
docker compose run --rm pipeline scenario-miner demo --inject-outage
```

```
running drop2 ...
  database route down for 12 s before index_new_frames (simulated outage)
  attempt 1 failed: database unreachable (simulated outage) - retrying in 5 s
  attempt 2 failed: database unreachable (simulated outage) - retrying in 10 s
  database route back up (simulated outage over)
  attempt 3 succeeded
drop2: 5 new scenes, 1,212 frames
  near-duplicates marked: 15
  snapshot v2 saved (code 213165d, rules-v2, ViT-B-32/laion2b_s34b_b79k)
running drop1 ...
drop1: 0 new scenes, snapshot v2 unchanged
```

`scenario-miner verify 2` then rebuilds snapshot v2 from its recorded inputs and code
fingerprint: `tags rebuilt: 705/705 identical ... verify v2: OK`.

![Prefect dashboard: the drop 2 run with the injected outage, all five steps completed](docs/img/prefect-dashboard.png)

**Training data: curated vs random, tracked in MLflow** ([details](docs/training-experiment.md))

```bash
docker compose up -d mlflow prefect-server
docker compose run --rm pipeline scenario-miner train-compare
```

```
  state only (no picture)  0.61 ± 0.16
  random         0.60 ± 0.14
  curated        0.58 ± 0.16      difference -0.022 (95% interval -0.039 … -0.006)
  result: random better
  final model: random on 400 frames (random better: 95% interval of curated - random (-0.039, -0.006) excludes 0)
  MLflow: http://localhost:5000/#/experiments/1   model registered: next-move v1
```

![MLflow parent run of train-compare: the recorded metrics (random 0.602, curated 0.580, state only 0.612, difference -0.022 with interval -0.039 to -0.006) and the start of the lineage tags](docs/img/mlflow-metrics.png)

**VLM tags vs rule tags** ([details](docs/vlm-tags.md))

```bash
docker compose --profile vlm run --rm vlm scenario-miner vlm-tag   # GPU service, ~2 h for 404 pictures
docker compose run --rm pipeline scenario-miner vlm-report
```

```
model Qwen/Qwen3.5-0.8B@2fc06364 · prompt 83a913fc · 404 front pictures
pictures x tags where VLM and rules disagree: 542
where VLM and rules disagree (human-judged): rules right 29/40 · VLM right 11/40
```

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

front frames + CAN labels ──▶ Prefect flow train_compare: curated vs random ──▶ MLflow runs
                                                       final model ──▶ MLflow registry (next-move)
front keyframes ──▶ vlm service (GPU, pinned VLM) ──▶ tags (source = 'vlm') ──▶ vlm-report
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
| Experiment tracking | MLflow 3.18.1 server (SQLite + file artifacts in a volume) and its model registry | Every fit and the registered model name their snapshot and data fingerprint; local, no outside account |
| Next-move model | scikit-learn logistic regression | Small, fast on CPU, easy to explain; fixed settings, no tuning |
| VLM | Qwen3.5-0.8B pinned to a revision, in its own CUDA image | Fits a 4 GB laptop GPU; no picture leaves the machine; the main image and CI stay CPU-only |
| Runtime | Docker Compose | `db`, `api`, `ui`, `prefect-server`, `toxiproxy`, `alert-inbox`, `mlflow`, the `pipeline` runner, the GPU `vlm` service (profile `vlm`) and an optional Jupyter `notebook` service |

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
`export-snapshot <version>` and `reset-demo --yes`; for week 4, `embed-training-frames`,
`label-report`, `train-compare [--budget 400 --seeds 20]` (the defaults are the
pre-registered values), `vlm-tag` (in the `vlm` service) and `vlm-report`.

## Tests

```bash
docker compose run --rm api pytest    # real PostgreSQL + pgvector, HashEmbedder
docker compose run --rm api ruff check .
docker compose run --rm api pytest -m clip   # optional: needs the real CLIP weights
docker compose run --rm api pytest -m training   # train-compare end to end on fixture data
```

Tests run against a real PostgreSQL with pgvector on a tiny synthetic dataset in the
nuScenes format, with a deterministic `HashEmbedder` instead of CLIP. CI
([workflow](.github/workflows/ci.yml)) runs lint and the unit tests, the Prefect pipeline end
to end with an injected outage and an alert, and `train-compare` end to end, on every push.
What each step covers is in [docs/testing.md](docs/testing.md).

## Documentation

| Page | What it covers |
| --- | --- |
| [Pipeline](docs/pipeline.md) | The data-drop demo, the outage and retries, snapshots, `verify`, the alert |
| [Training data experiment](docs/training-experiment.md) | The pre-registered curated-vs-random comparison, results, limits, MLflow lineage |
| [VLM tags](docs/vlm-tags.md) | Model choice, the three measurements against rules and human judgement, limits |
| [Scenario tags](docs/scenario-tags.md) | How tag precision was judged, what the judging changed, coverage |
| [Taxonomy](docs/taxonomy.md) | Every tag's rule, thresholds and known limits |
| [Search quality](docs/search-quality.md) | A judged check of CLIP search, and the HNSW filter fix |
| [Near-duplicates](docs/near-duplicates.md) | What the 0.99 cut-off marks and how it was chosen |
| [Testing](docs/testing.md) | What the test suite and each CI step cover |
| [Design decisions](docs/design-decisions.md) | Every design choice with its alternatives and trade-offs |

## Roadmap

- [x] **Week 1:** ingest, CLIP frame embeddings, text search API, Docker Compose, CI
- [x] **Week 2:** scenario taxonomy and 14 rule-based tags from HD map + CAN bus + 3D boxes,
  precision judged by eye, coverage and redundancy report, tag filters in search, Streamlit
  UI
- [x] **Week 3:** Prefect pipeline over data drops (ingest → index → tag → near-duplicates →
  snapshot) with retries, fault injection and alerts; verifiable dataset snapshots;
  embedding cache; near-duplicates marked at a cut-off chosen by eye; pipeline in CI
- [x] **Week 4:** curated vs random training data at equal size (pre-registered, Prefect
  flow, MLflow tracking and model registry), a local VLM's tags measured against the rule
  tags and my judgements, results write-up

## Data license

nuScenes is licensed under CC BY-NC-SA 4.0 for non-commercial use. No nuScenes data is
stored in this repository, except the camera frames visible in the search-UI screenshot
(`docs/img/search-ui.png`), which is shared under the same CC BY-NC-SA 4.0 licence with
credit to nuScenes (© Motional).
