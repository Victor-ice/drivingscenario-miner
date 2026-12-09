# Design decisions

Why the project is built the way it is. Each entry gives the decision, the reason, the
alternative that was considered, the trade-off, and a one-sentence version to say out loud.
New entries are added as the project grows.

## Storage and search

### PostgreSQL + pgvector instead of a dedicated vector database

- **Decision:** CLIP vectors live in a `vector(512)` column on the `frames` table, next to
  the scene, sample and 3D-box metadata.
- **Why:** search needs to rank by similarity, filter by camera, and join scene details and
  object counts. With vectors next to the metadata that is one SQL statement
  ([search.py](../src/scenario_miner/search.py)). With a separate vector database (Weaviate
  was the alternative) it is two systems to run and keep in sync, plus a second round trip
  to fetch and join metadata.
- **Trade-off:** dedicated vector databases scale further and have more features (hybrid
  keyword + vector search, sharding, built-in pre-filtering). At 2,424 vectors none of that
  matters. I would revisit at millions of vectors or if I needed hybrid search.
- **Say it:** "Performance wasn't the constraint at this scale, so I kept vectors next to
  the metadata: one database, and one query that filters, ranks and joins."

### HNSW index, and `hnsw.iterative_scan = strict_order`

- **Decision:** an HNSW index with `vector_cosine_ops`, and every search sets
  `SET LOCAL hnsw.iterative_scan = strict_order` in the same transaction.
- **Why:** pgvector's HNSW applies `WHERE` filters *after* the index scan. The scan returns
  about 40 nearest candidates (`ef_search`), then the camera filter throws away the other five
  cameras, so `LIMIT 50` can silently return fewer rows. Iterative scan keeps searching until
  enough rows pass the filter; `strict_order` keeps the results in exact distance order.
- **Measured:** forcing the HNSW plan with `channel = 'CAM_FRONT' LIMIT 50` returned 14 rows
  with iterative scan off and 50 with it on.
- **Trade-off:** at 2,424 rows the planner usually skips HNSW (B-tree on `channel` plus an exact
  sort is cheaper), so today the setting is a safeguard. It matters once the table grows.
- **Say it:** "Vector indexes post-filter, so filtered queries can return too few results. I
  measured it, 14 of 50, and fixed it with pgvector's iterative scan." Weaviate avoids the
  same problem by pre-filtering with an allow-list; being able to compare the two is useful.

### Cosine similarity on L2-normalised vectors

- **Decision:** embeddings are L2-normalised and compared with cosine distance (`<=>`).
- **Why:** CLIP is trained with cosine similarity between image and text embeddings. On
  unit vectors cosine and inner product give the same ranking.
- **Note on scores:** raw scores are low and close together (about 0.22 to 0.34). CLIP
  multiplies them by a learned temperature (`logit_scale`, about 100) before softmax during
  training, so only the ranking is meaningful, not the absolute number.
- **Say it:** "The scores look low because CLIP is trained on scaled cosine similarities; I
  treat them as a ranking, not a confidence."

## Data pipeline

### Read nuScenes JSON tables directly, without the devkit

- **Decision:** [nuscenes.py](../src/scenario_miner/nuscenes.py) loads the JSON tables and
  does the joins itself (camera channel via `calibrated_sensor` to `sensor`; ego pose from the
  `LIDAR_TOP` keyframe).
- **Why:** ingest needs only a handful of joins. The devkit pulls in heavy dependencies and
  hides the data model; reading the tables keeps the image small and shows I understand the
  schema.
- **Trade-off:** if nuScenes changed its table format I would have to update the reader.
- **Say it:** "I only needed a few joins, so I read the tables directly instead of taking on
  the devkit's dependencies."

### Ingest is an idempotent upsert that never touches embeddings

- **Decision:** `INSERT ... ON CONFLICT (token) DO UPDATE` for every table, updating every
  column except `token` and `embedding`, in one transaction, in foreign-key order.
- **Why:** you can re-run ingest safely (fixed data, new split) without duplicating rows or
  wiping CLIP vectors that took minutes to compute. Tests prove all three: same counts after
  two runs, changed rows really update, and existing embeddings survive.
- **Say it:** "Ingest and indexing are separate, re-runnable steps; re-ingesting metadata
  never throws away the expensive embeddings."

### Incremental indexing in committed batches

- **Decision:** `index` embeds only frames with `embedding IS NULL`, in batches of 32, and
  commits after every batch. It snapshots the to-do list first.
- **Why:** CLIP on CPU takes minutes for 2,424 images. If it crashes, finished batches are
  already saved and the next run picks up where it stopped (this happened for real: a rerun
  did 2,296 of 2,424). Batching is faster than one image at a time. Snapshotting avoids
  holding a long transaction open while writing to the same table.
- **Bad images:** if a batch fails to read, it is retried one frame at a time; the bad frame
  is logged and left NULL, so the next run retries it.
- **Known gap:** `--reindex` (re-embed everything, e.g. after changing model) is not
  resumable, because it ignores the NULL filter. A fix would record which model produced
  each vector.
- **Say it:** "Indexing is resumable: it only embeds what's missing and commits per batch,
  so a crash costs at most one batch."

### Coarse object groups (`category_group`)

- **Decision:** nuScenes' 23 dotted categories are reduced to their first segment
  (`vehicle.bus.rigid` to `vehicle`), except every `human.*` becomes `pedestrian`.
- **Why:** search results show object counts per frame; a few groups are readable, 23 are
  not. "Pedestrian" is the field's word.
- **Limit:** a cyclist can't be detected from the category alone (it's a `vehicle.bicycle`
  box with the attribute `cycle.with_rider`), which week 2's tags will need to handle.

## Search quality (measured)

- 8 queries, top 5 front-camera hits each, judged by eye (full table in the README).
- **Works:** whole-scene concepts (construction, bus, truck, parking lot, intersection,
  night): 5/5.
- **Fails:** small objects and actions: "cyclist riding a bicycle" 0/5, "pedestrian crossing"
  found night scenes with people but 0/5 actually crossing.
- **Why:** CLIP embeds the whole frame into one vector, so a small object barely moves it,
  and an action loses to the objects in the picture.
- **Also:** the top 5 is often one scene, because keyframes 0.5 s apart look nearly
  identical.
- **What it motivates:** week 2 tags from 3D boxes and ego motion; week 3 near-duplicate
  removal.
- **Say it:** "CLIP is good at scene-level retrieval and weak on exactly the small long-tail
  objects AV teams care about, which is why I add structured tags from the 3D labels."

## API and runtime

### API creates the schema on start; `/health` checks the database

- **Decision:** the API runs `init_db` (idempotent) when it creates its engine; `/health`
  runs `SELECT 1` and returns 503 if the database is down.
- **Why:** someone opening `/docs` after `docker compose up` but before `ingest` gets empty
  results, not a 500. A health check that doesn't touch the database would say "ok" while
  every real request fails.

### Lazy loading with a lock

- **Decision:** the database engine and CLIP model load on first use, behind a lock with a
  double check.
- **Why:** the app starts instantly and tests can inject a fake embedder. The lock stops two
  simultaneous first requests from loading CLIP (hundreds of MB) twice.

### Ports bound to localhost

- **Decision:** compose publishes ports as `127.0.0.1:PORT:PORT`.
- **Why:** Docker Desktop otherwise exposes them on every network interface. The notebook
  service runs Jupyter with no password, so that would mean code execution for anyone on the
  same Wi-Fi; the database has the password `miner`.
- **Say it:** "It's a local dev stack, so nothing listens beyond localhost."

## Testing and CI

### Tests run against real PostgreSQL + pgvector, with a fake embedder

- **Decision:** tests use a real `scenario_miner_test` database (compose locally, a service
  container in CI), a tiny synthetic dataset in nuScenes format, and a deterministic
  `HashEmbedder`. The one real-CLIP test is behind a `clip` marker.
- **Why:** the risky parts are SQL (upserts, the vector query, iterative scan), which SQLite
  or mocks can't test. A fake embedder keeps tests fast and means CI needs neither the CLIP
  weights nor the dataset.
- **Say it:** "I mock the expensive model, never the database, because the database is
  where the bugs are."

### Small things that prevent big confusion

- `.gitattributes` forces LF line endings, so files edited on Windows still run inside Linux
  containers.
- CPU-only PyTorch is installed from PyTorch's CPU index, which keeps the image far smaller
  than the default CUDA build.
- CLIP weights are cached in a Docker volume, so they download once.
