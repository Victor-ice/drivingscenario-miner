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

- 8 queries, top 5 front-camera hits each (40 hits), judged by eye by the project owner
  (full table in the README).
- **Works:** whole-scene concepts (construction, truck, parking lot, intersection): 5/5;
  "a bus" 3/5 (a white shuttle van came back as a bus).
- **Fails:** small objects and actions: "cyclist riding a bicycle" 0/5, "pedestrian crossing
  at night" found night scenes with people (3/5) but 0/5 actually crossing; "rainy street"
  0/5, it returned dark roads, not wet ones.
- **Why:** CLIP embeds the whole frame into one vector, so a small object barely moves it,
  and an action loses to the objects in the picture.
- **Also:** the top 5 is often one scene, because keyframes 0.5 s apart look nearly
  identical.
- **What it motivates:** week 2 tags from 3D boxes and ego motion. Week 3's near-duplicate
  marking does not fix the one-scene top 5: at 0.99 it collapses long standstills and marks
  only 6 of 404 front-camera frames. That needs per-scene diversity in ranking (future work).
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

## Scenario tags (week 2, with the numbers measured on nuScenes mini)

### Rule-based tags from map + ego signals + boxes, before any AI-model tags

- **Decision:** week 2 tags every sample with rules that join three sources: the HD map
  (nuScenes map expansion), the ego car's own signals (CAN bus: speed, brake, yaw rate, turn
  signals, acceleration) and the labelled 3D boxes. Tags from a vision-language model come
  in week 4.
- **Why:** last week's evaluation showed CLIP misses small objects and actions (cyclist 0/5,
  pedestrian actually crossing 0/5). The answers are already in the data: the box labels say
  `cycle.with_rider`, the map says where crosswalks and intersections are, CAN says when we
  braked. Rules are cheap, deterministic, and explainable line by line. Doing them first
  also gives week 4 something to measure the VLM against.
- **Trade-off:** rules only find what someone thought to write a rule for, and depend on
  labelled boxes that a raw fleet log wouldn't have. That's the case for VLM tags later.
- **Measured:** 14 tags, 705 tag rows over 404 samples on mini. Owner-judged precision on
  samples of up to 10 hits: 9 of 14 tags had no wrong judged hit (stopped 9/9, turning_left
  10/10, turning_right 9/9, hard_braking 3/3, first_in_line 10/10, night 10/10, and on tiny
  samples pedestrian_on_crosswalk 2/2, cyclist 1/1, ego_lane_change 1/1);
  pedestrian_in_path 9/10; four were poor: at_intersection 1/10, cut_in 2/18, rain 0/10,
  congestion 0/3. Tags from the car's own CAN signals and from image brightness were right
  on every judged hit; the weak ones were at_intersection (map), cut_in and congestion
  (other cars' motion) and rain (scene text). The CAN tags were judged from camera images
  (now and about 1 s earlier), which cannot show 3 m/s², 0.5 m/s or 0.1 rad/s, so for them
  "right" means the images were consistent with the tag: a plausibility check.
- **Say it:** "I derive scenario attributes by joining map, ego signals and detections. On
  mini, the ego-signal tags looked right on every judged hit, and the interaction tags were
  where the rules needed fixing: cut-in was 2 out of 18 before I added a heading check."

### Taxonomy mirrors the situations AV teams curate for

- **Decision:** tags grouped as intersection (`at_intersection`, `first_in_line`), lane
  change / cut-in, pedestrian interaction (`pedestrian_in_path`, `pedestrian_on_crosswalk`,
  `cyclist`), congestion, ego driving (`hard_braking`, turning, `stopped`) and conditions
  (`night`, `rain`). Each has a written rule and thresholds in `docs/taxonomy.md`.
- **Why:** these are the situations end-to-end driving teams balance training data across.
  `first_in_line` (stopped at a stop line with no car in front) is the kind of attribute
  that exists in no label; by design it needs map + pose + boxes together (on mini the boxes
  part never had to decide anything; see Measured).
- **Trade-off:** thresholds (e.g. hard braking at −3 m/s², pedestrian corridor ±2.5 m by
  20 m) are starting points; each is checked by eye on real frames, and only adjusted once,
  with the reason recorded. `rain` rests on one scene description and is marked weak.
- **Measured:** `rain` was judged 0/10: its only scene says "Night, after rain" (wet road,
  no rain). After the fix it has 0 hits on mini, which is reported as a data limit.
  `first_in_line` was judged 10/10 (67 hits), but its "no vehicle between us and the stop
  line" check never decided anything on mini. nuScenes stop lines are areas the car stands
  on: every stopped sample with a stop line ahead has it 1.4–4.27 m ahead of the rear axle,
  inside the car or at most about 1 m past its front bumper (about 3.4 m), so there is no room for another car and
  the check rejected 0 of 106 stopped samples. The 10/10 confirms the map + CAN part; the
  queue check is unit-tested only, because mini never has our car second in line.
- **Say it:** "The taxonomy follows the posting's situations. First in line at a stop line
  was right on 10 of 10 judged hits, but when I checked why, the 'no car in front' part had
  never been tested by the data: on mini the stop line is always under the car. So I can
  vouch for the map and CAN part; the queue part is unit-tested and needs data with a
  queue."

### Download the map and CAN expansions instead of guessing

- **Decision:** use nuScenes' free map expansion (lanes, intersections, crosswalks, stop
  lines as shapes) and CAN bus expansion (vehicle signals up to ~100 Hz).
- **Why:** without the map, "intersection" can only be guessed from the car turning and
  lane changes can't be detected at all; without CAN, braking is estimated from positions
  every 0.5 s. Both are listed skills in the target posting ("HD map structures", "CAN").
- **Trade-off:** two extra downloads (~430 MB map, ~1.8 GB CAN) and readers for two more
  formats. Some nuScenes scenes have gaps in CAN; those samples simply get no CAN-based
  tags, and the report counts them.
- **Measured (CAN units, checked rather than assumed):** `vehicle_speed` is km/h (checked
  against the distance between consecutive ego poses), `yaw_rate` is deg/s with left
  positive, `longitudinal_accel` is m/s² with braking negative. `brake_switch` takes the
  values 1, 2 and 4, so it is not a yes/no; "brake pressed" is taken from the pedal value
  > 0 (true in 29% of samples). On mini all 404 samples have CAN data within 0.5 s.
- **Say it:** "I didn't trust the unit names: CAN speed turned out to be km/h and yaw rate
  deg/s, which I confirmed against the ego poses before writing any rule."

### Python + Shapely with our own map reader (not the devkit, not PostGIS)

- **Decision:** read the map JSON ourselves (nodes → polygons with holes), use Shapely for
  point-in-polygon and nearby-shape queries, NumPy for box tracks and CAN, and store the
  results in Postgres.
- **Alternatives:** the nuScenes devkit (less code, but a heavy dependency that hides the
  data model, reversing a week 1 decision); PostGIS (spatial SQL inside the database, but a
  different DB image and the time-series rules like cut-in and braking still need Python).
- **Say it:** "The map is just nodes and polygons in JSON; reading it myself took about 50
  lines and means I can explain every join."

### Tags per sample, in one long `tags` table

- **Decision:** a tag attaches to a sample (one moment, every 0.5 s), stored as rows
  `(sample_token, tag, source, version, detail)`, not one boolean column per tag.
- **Why:** per-sample tags plug straight into search as filters ("bus" + `at_intersection`)
  and into SQL counts. The long table means a new tag needs no schema change, `source` lets
  VLM tags sit next to rule tags in week 4, `version` sets up week 3's dataset versioning,
  and `detail` stores the numbers that fired the rule, so every tag can be audited.
- **Trade-off:** real scenarios have duration (a cut-in lasts seconds). Per-sample tags mark
  the moments inside it; grouping them into events with start and end is deliberately left
  for later.
- **Say it:** "Tags are long-format rows with source and version, so rules, models and
  re-runs coexist and every tag carries the evidence that produced it. That evidence is
  what let me fix cut-in: the 16 wrong hits all had another car 42° to 156° off our
  heading."

### All geometry in the ego frame

- **Decision:** every rule works in the car's own frame (x forward, y left, metres), with one
  helper converting global box and map coordinates using the ego pose.
- **Why:** "in our path" and "ahead of us" are simple comparisons in that frame
  (`3.5 ≤ x ≤ 20 and |y| ≤ 2.5`) and identical in every city.
- **Measured:** the frame's origin is the rear axle, not the front of the car. The one wrong
  `pedestrian_in_path` hit (9/10) was a pedestrian at x = 0.38 m, beside the car. The
  corridor now starts at x = 3.5 m (the bumper is about 3.4 m ahead of the rear axle). Box
  headings are also turned into the ego frame (0° = same direction as us), which is what the
  cut-in and congestion fixes use.
- **Say it:** "Everything is in the car's frame, and I learned where its origin is the hard
  way: a pedestrian 0.4 m 'ahead' of the rear axle is standing next to the door."

### Redundancy measured first, in week 2

- **Decision:** store the CLIP similarity of each frame to the previous keyframe of the same
  camera, and report its distribution; week 3 marks near-duplicates from it (nothing is
  deleted).
- **Why:** last week's top-5 results were often one scene repeated. Measuring first means
  the dedup threshold in week 3 is chosen from data, not guessed.
- **Measured:** over 2,364 pairs of consecutive keyframes from the same camera, the CLIP
  cosine similarity has median 0.933, 90th percentile 0.987 and 99th percentile 0.996;
  913 pairs (39%) are above 0.95. The Coverage page draws the histogram.
- **Trade-off:** 0.95 was a provisional cut-off read off this distribution, not yet checked
  by looking at pairs. Week 3 did that check by eye and moved the marking cut-off to 0.99
  (see "Near-duplicates marked, with a cut-off judged by eye" below); the coverage report
  keeps 0.95 only as a fixed reference line. Nothing is deleted.
- **Say it:** "Neighbouring keyframes are very similar to CLIP: median cosine 0.93, and two
  in five pairs above 0.95. I measured that first, then checked pairs by eye before fixing
  the near-duplicate cut-off."

### Streamlit UI that only talks to the API

- **Decision:** a separate `ui` Compose service in Streamlit (Python, no JavaScript) with a
  Search page and a Coverage dashboard; it calls the FastAPI endpoints and never the
  database.
- **Why:** the owner can read every line of it, "dashboards" is in the target posting, and
  keeping the API as the single access layer means the UI can't drift from what the API
  tests cover.
- **Trade-off:** Streamlit reruns the script on every click and isn't built for large
  production apps; fine for an internal analysis tool.

### Tag precision is judged by a person, with a second judge (blind for 13 of 14 tags)
- **Decision:** the owner judges every sampled tag hit by eye. An AI model
  judges the same hits separately, without seeing the owner's answers (this
  held for 13 of the 14 tags; see Measured). Hits where the two disagree get a
  second look, and the agreement rate is reported next to precision.
- **Why:** precision needs ground truth. If a model were the only judge, we'd
  be measuring "rules agree with the model", and the model's own error rate is
  unknown. A person-checked set is also what week 4 needs to score VLM tags
  against. Two separate judges show how clear each tag definition is: low
  agreement means the definition is ambiguous, not that one judge is careless.
- **Trade-off:** it costs a person's time (125 hits, about 30–45 min), and the
  samples are small (1 to 18 hits per tag), so precision is a rough estimate.
  The model judge saw images only, not the numbers behind each rule.
- **Measured:** 125 hits judged. The model judged 13 of the 14 tags blind; on
  those, where both judges gave a yes/no answer, they agreed independently on
  71 of 85 (84%). For `at_intersection` the model saw the owner's first answers
  before judging, so those pairs are not independent (2 of 9 agreed; 73 of 94
  over all 14 tags). The owner then re-checked every disagreement; the final
  labels, and every precision number in the README and `docs/taxonomy.md`, are
  the owner's own judgement. 19 hits were "can't tell from the image"
  for the owner (8 of 10 for `pedestrian_on_crosswalk`, 9 of 10 for `cyclist`,
  because those rules look 30 m all around and the sheet shows the front camera
  only), so those two tags rest on 2 and 1 judged hits.
- **Say it:** "I hand-labelled a sample for every tag, had a model label the
  same sample blind for 13 of the 14 tags, and re-checked every disagreement.
  On the blind tags we agreed on 84% before talking; agreement tells me which
  definitions are fuzzy, precision tells me which rules are wrong."

### Rules were tightened once after judging, and never to create hits
- **Decision:** a tag whose wrong hits share one cause visible in the `detail`
  numbers gets one change: a threshold or one added condition, with old value,
  new value, reason and judged counts in a comment in `tags/thresholds.py`.
  Precision is not re-judged afterwards; the fix is described by what it does
  to the judged sample.
  The tag rows' `version` went from `rules-v1` (the rules the owner judged) to
  `rules-v2` (after the four fixes); `tag` replaces all rule rows, so the two
  never mix.
- **What changed:** `cut_in` 2/18 → added "other vehicle's heading within 30° of
  ours" (wrong hits were 42°–156° off, the real cut-ins 18° and 27°): removes
  16 of 16 wrong, keeps 2 of 2 correct, 18 → 2 hits on mini. `congestion` 0/3 →
  count only vehicles ahead of our bumper going our way (all three hits counted
  oncoming cars): 3 → 0 hits. `rain` 0/10 → "after rain" is not rain: 40 → 0
  hits. `pedestrian_in_path` 9/10 → corridor starts at x = 3.5 m: removes the 1
  wrong hit, keeps 9 of 9, 53 → 52.
- **Not changed:** `at_intersection` 1/10. Six of the wrong hits are one stopped
  position at a junction mouth that the map itself puts inside the
  intersection; depth into the junction (1.2–5.3 m for wrong hits, 2.3 m for
  the right one), stop-line areas and speed don't separate right from wrong
  without a rule that only fits these samples. The limit is documented instead.
- **Trade-off:** the 30° heading check misses a car that cuts in at a sharp
  angle; `congestion` and `rain` now have 0 hits on mini, which is the honest
  result (mini has no queue ahead of us and no falling rain), not a bug.
- **Say it:** "I changed each rule at most once, only where the numbers showed
  one cause: a heading check took cut-in from 16 false alarms out of 18 to none
  on the judged sample, and I left at-intersection alone because nothing in the
  data separated its errors."

### Night threshold chosen from the brightness histogram
- **Decision:** `night` = mean grey level of the front image (shrunk to 64×64)
  below 90 on a 0–255 scale.
- **Why:** on mini the 7 day scenes span 93.2–114.5; the 3 night scenes lie
  below 83.5 except 13 lit-street samples of scene-1094 at 93.4–102.7. Nothing
  falls between 83.5 and 93.2, so 90 sits in the gap: 108 samples, no day
  sample. Judged 10/10.
- **Trade-off:** the gap is under 10 grey levels wide and 13 night samples on a
  lit street fall on the day side; tunnels or heavy overcast could trigger it
  on other data.
- **Say it:** "I picked the night threshold from the gap in mini's brightness
  histogram, 83.5 to 93.2, rather than a round number, and 10 of 10 judged hits
  were night."

## Pipeline, snapshots and near-duplicates (week 3, with the numbers measured on nuScenes mini)

Measured on the owner's laptop (8 CPUs, no GPU) on 2026-12-17, with `reset-demo --yes`
followed by `demo --inject-outage`: 69 s wall clock for the whole demo including container
start, with every embedding from the cache, in the run recorded in the README (after the
final-review fixes). Earlier runs took 72 s, and 54 s after the permanent-outage alert run,
which had already ingested drop 1.

### Data drops instead of one static dataset
- **Decision:** split nuScenes mini into two drops (scenes sorted by name, 5 + 5) and
  process them one after the other, incrementally.
- **Why:** mini never changes, so a pipeline that reruns would only redo the same work,
  which looks staged. Drops behave like new recordings arriving, so every step has real
  new work, and "what did this drop add?" becomes an answerable question.
- **Trade-off:** it is a simulation of arrival (one download, split), and the demo's first
  line says so: "drops: simulated arrival of recordings (nuScenes v1.0-mini split into 2
  drops by scene name)". The sort happens to put all three night scenes in drop 2; the split
  was not chosen for effect.
- **Measured:** drop 1 = 5 scenes, 202 samples, 1,212 frames, 368 tag rows; drop 2 = the
  other 5 scenes, 202 samples, 1,212 frames, 337 tag rows. Together 705, the same as week 2's
  one-shot `tag` run, and `verify` confirms 705/705. Rerunning a covered drop prints "0 new
  scenes, snapshot v2 unchanged", takes 0.05–0.07 s in Prefect and creates no snapshot. After
  a failed run had ingested drop 1 but not embedded it, the next run finished the drop.
- **Say it:** "Mini is one download, so I split it into two drops of five scenes to simulate
  recordings arriving. Drop 2 processed only its own 1,212 frames, and rerunning drop 1
  took 0.07 seconds and created nothing."

### Prefect, with its dashboard
- **Decision:** orchestrate ingest → index → tag → near-duplicates → snapshot as a Prefect
  flow, with a Prefect server and its web UI in Docker Compose.
- **Why:** retries, backoff, failure hooks and run history come built in, and the
  dashboard shows failed attempts and the recovery at a glance. Lighter than Airflow
  (no separate scheduler or webserver to run) and named in the posting.
- **Alternatives:** Prefect without a server (retries only visible as log lines);
  Airflow (heavier for a one-machine project).
- **Trade-off:** one more service to run and pin (Prefect 3.9.8 in `pyproject.toml` and the
  same tag for the server image). Prefect's own log lines are noisy, so the CLI prints its
  own short summary; the dashboard keeps every line.
- **Measured:** five tasks per drop, each with 3 retries and 5 / 10 / 20 s backoff. In the
  README's recorded demo, drop 1's flow ran 22 s and drop 2's ran 40 s, including the
  outage, by Prefect's run time; earlier runs took 25 s and 40 s, and 17 s and 30 s.
  Drop 2's `index_new_frames` task shows a run count of 3 and the other four tasks show 1.
- **Say it:** "Each drop is a Prefect flow of five tasks with three retries and 5, 10, 20
  second backoff. Drop 2 ran in 40 seconds through an injected outage, and the dashboard
  shows the index task's three attempts."

### Fault injection with a real network failure
- **Decision:** `--inject-outage` cuts the pipeline's database connection through a
  toxiproxy proxy for long enough that two attempts fail and the third succeeds; a
  `permanent` variant exhausts retries to show the alert.
- **Why:** retries that are never seen working prove nothing. Raising an exception in our
  own code would test our code, not the retry; a refused connection is the real thing.
  Deliberate, labelled failure is standard practice (fault injection, chaos testing).
- **Trade-off:** one more service; only the pipeline goes through the proxy, so the API
  and UI are unaffected. CI has no toxiproxy, so its tests pause a small in-process TCP
  forwarder instead (also real refused connections).
- **Measured:** drop 2 in the README's recorded demo, from Prefect's log timestamps, with
  t = 0 at the first failure:
  - attempt 1 failed at t = 0 s;
  - attempt 2 failed at t = 5.0 s;
  - the proxy came back at t = 12.0 s;
  - attempt 3 started at about t = 15 s and succeeded at t = 22.2 s, after loading 1,212
    vectors from the cache.

  The error is psycopg's "Connection refused" on the proxy port. Four recorded demo runs
  (2026-12-13 and three times on 2026-12-17) show the same pattern: two failures, then
  success.
- **Say it:** "I didn't just configure retries, I proved them: the demo cuts the database
  for 12 seconds, attempts at 0 and 5 seconds fail, the third succeeds after it comes back,
  and when retries run out an alert fires."

### Alerts to a webhook
- **Decision:** when a task exhausts its retries, the flow-level failure hook posts one
  alert to a webhook: a small local alert inbox by default, Slack when a Slack webhook URL
  is set (`ALERT_WEBHOOK_URL`; the payload has Slack's `text` field).
- **Why:** retries cover short glitches; a person has to hear about the rest. A webhook
  works with Slack, Teams or anything else without changing code.
- **Trade-off:** the local inbox is a stand-in for a real channel. The alert text includes
  the raw driver message (an internal container address), which is noisy but not secret;
  the webhook URL itself is never printed.
- **Measured:** `run-drop drop1 --inject-outage permanent` made 4 attempts with 5, 10 and
  20 s waits. On the timed run the flow failed after 41.4 s of Prefect run time (48.4 s wall
  clock), and exactly one alert reached the inbox; the CLI read it back and printed it.
  Tests assert one alert per failed run, and that a failed delivery is logged without hiding
  the flow's own failure.
- **Say it:** "Retries cover glitches and alerts cover the rest: with the database down for
  good, four attempts failed over 41 seconds and exactly one alert landed in the inbox, or
  in Slack with one environment variable."

### Snapshots as immutable manifests in Postgres (not DVC)
- **Decision:** each drop creates a numbered snapshot: its sample list, near-duplicate marks
  and cut-off, code fingerprint and git commit, rules version, embedding model, SHA-256
  fingerprints of its input files (metadata JSON, maps, CAN files, front-camera images, and
  the images of all six cameras) and a hash of its tags. Never modified after creation;
  exported as a JSON manifest.
- **Why:** the dataset lives in Postgres rows, and DVC versions files, so DVC would
  version database dumps. Manifests with content hashes are the same idea as DVC or
  lakeFS, applied where the data actually lives. Week 4 trains on a named snapshot, so
  every result points back to its exact data.
- **Trade-off:** our own code instead of a known tool; it records identifiers for code and
  model, not copies of them. Immutability holds because no code path updates a snapshot,
  not because the database forbids it.
- **Measured:** v1 = 5 scenes, 202 samples, 1,212 frames, 148 near-duplicate marks; v2 =
  10 scenes, 404 samples, 2,424 frames, 163 marks. The exported `v2.json` is 24 KB,
  holding tokens and hashes and no images.
- **Say it:** "DVC versions files; my dataset is rows in a database, so I versioned it as
  immutable manifests with content hashes. v2 is 404 samples and 705 tag rows described by
  a 24 KB manifest, and every model run names its snapshot."

### Verify by rebuilding, not by comparing stored values
- **Decision:** `verify <version>` checks the code fingerprint, rules version, embedding
  model and input fingerprints. It then rebuilds the tags from the ingested database rows
  plus the map, CAN and image files and compares hashes, re-embeds a seeded sample of frames
  within a stated tolerance, and re-marks near-duplicates with the snapshot's stored
  cut-off.
- **Why:** a snapshot that cannot rebuild its own results is just a label.
- **Code identity:** verify keys on a fingerprint of the source files that shape results,
  not on the git commit. A README commit changes the commit, so it is only reported; a
  changed tag rule changes the fingerprint, and verify refuses to claim a rebuild.
- **Trade-off:** CLIP on CPU is not promised bit-identical across machines, so embeddings
  are checked within a cosine tolerance (≥ 0.999) on 20 seeded frames, bypassing the cache,
  and the output says so; tags must match exactly. Verify does not re-ingest: ego poses and
  3D boxes come from the ingested rows. The metadata fingerprint detects a changed nuScenes
  JSON file, but nothing re-derives the rows from it, so rows that were wrong when the
  snapshot was taken would also be wrong in the rebuild. Every camera's images are
  fingerprinted, because the embeddings and the near-duplicate marks read all six; hashing
  them costs about 10 s per snapshot and per verify.
- **Measured:** `verify 2` gave tags rebuilt 705/705 identical, embeddings 20/20 within
  tolerance, and near-duplicates re-marked 163/163 identical at cut-off 0.99, in 29 s wall
  clock (19 s before the all-camera image fingerprint was added). The 0.95 snapshots from
  2026-12-13 also passed: 705/705, 20/20, 774/774. Tests make verify fail when the code,
  rules, embedder, inputs (a rear-camera image included) or tags change, and the CI
  pipeline step verifies both snapshots the Prefect flow made.
- **Say it:** "verify v2 rebuilds all 705 tag rows from the ingested rows plus the raw map,
  CAN and image files and gets an identical hash, re-embeds 20 frames without the cache, and
  refuses to claim anything if result-affecting code changed."

### Near-duplicates marked, with a cut-off judged by eye
- **Decision:** mark a frame when its CLIP cosine to the last kept frame of the same camera
  is ≥ 0.99, so a long still stretch collapses to one kept frame. Marked, never deleted;
  each snapshot stores its own cut-off. 0.99 replaces the provisional 0.95.
- **Why:** the threshold decides what training data looks like, so it needs evidence, not
  a guess; keeping the rows means the cut-off can change later without re-ingesting.
- **How:** 8 random consecutive pairs per similarity band, judged by the owner ("does B
  show anything new?"). The rule was fixed in advance: the lowest band edge from which
  every band has ≥ 90% "nothing new".
- **Measured:** owner's "nothing new" share per band (can't-tell pairs left out):
  0.90–0.93 2/7, 0.93–0.95 6/8, 0.95–0.97 7/8, 0.97–0.99 5/8, 0.99–1.00 7/8. **No band met
  the rule**, so the owner chose the closest band, 0.99+ at 7/8 (88%). At 0.99, 163 of 2,424
  frames are marked (7%), against 774 (32%) at 0.95. An AI model judged the same pairs blind
  as a second judge. They agreed on 25/40 at first, because the owner had counted any
  visible change as "something changed". The owner re-judged with the question "does B add
  anything for training?". Most changes moved to the model's answer, but at least 4 pairs
  that both had called "something changed" became "nothing new" for the owner only.
  Agreement went from 25/40 to 32/39.
- **What 0.99 marks:** long standstills only. All 163 marks come from three stops:
  scene-0553 108, scene-0757 40, scene-1100 15. Most are side and rear cameras; only 6 of
  404 front-camera frames are marked. Drop 2's 15 come only from scene-1100's night stop:
  the median consecutive cosine while stopped is 0.974 there against 0.989 in scene-0553,
  so fewer pairs reach 0.99.
- **Trade-off:** whole-image CLIP similarity is a weak near-duplicate signal: the shares do
  not rise with similarity (5/8 at 0.97–0.99), and 8 pairs per band is a small sample. 0.99
  is the conservative side: it keeps some frames that add little, rather than marking
  frames that do add something. It thins out standstills but does not stop one scene from
  filling a search top 5; that needs per-scene result diversity (future work).
- **Say it:** "I fixed the rule before looking: the lowest band where 90% of pairs add
  nothing. No band passed, so I chose 0.99, which was 7 of 8. I wrote down that CLIP
  similarity is a weak duplicate signal instead of tuning to a nicer number."

### Content-addressed embedding cache
- **Decision:** cache CLIP vectors by (hash of image bytes, model identity). `index`
  checks the cache first; the output always says how many vectors came from cache and
  how many were computed. Resetting the demo keeps the cache.
- **Why:** embedding 1,212 frames on a CPU takes minutes, which would make every demo run
  slow and every rerun wasteful. Keying on content and model means a changed image or a
  new model can never get a stale vector.
- **Trade-off:** the first run on a new machine is still slow; `verify` bypasses the
  cache so its embedding check stays real. Every image is still read once per run to
  hash it.
- **Measured:** filling the cache for all 2,424 frames took 3 min 0 s of CLIP on the CPU.
  From the cache, drop 1's index task (1,212 frames, images read and hashed) took 10–18 s,
  and the whole demo took 54–72 s. Every demo run printed "1,212 from cache, 0 computed" for
  both drops.
- **Say it:** "Recomputation is the most expensive thing in the pipeline: 3 minutes of CPU
  for 2,424 frames. Embeddings are cached by content hash and model, so the demo runs in
  about a minute, and a new model or a changed image can't hit a stale entry."

## Training data and VLM tags (week 4, with the numbers measured on nuScenes mini)

Week 4 links scenarios to model performance (Data Analyst posting) and ties every model to
the exact data it was trained on (MLOps posting).

Measured on the owner's laptop: the VLM on its GTX 1650 Ti (4 GB) on 2026-12-17, the
training comparison on the CPU on 2026-12-19. `train-compare` took 2 min 19 s wall clock,
including container start, for 1,000 fits plus the final model. A second run in a new
process printed every number identically; only the registered version differed (v2,
because v1 already existed). After the final model's training frames and the training-code
fingerprint were added to the MLflow records (same day), MLflow was emptied and both runs
repeated: every printed number was the same again, and the registry again got v1 and v2.

### MLflow for experiment tracking and the model registry
- **Decision:** an MLflow server in Docker Compose (http://localhost:5000). Every training
  fit is a child run that records its method, seed, fold, C and training size as params and
  carries the parent run's lineage tags: snapshot version, dataset fingerprint, code
  fingerprint, training-code fingerprint, label version, git commit and embedder. The final
  model is registered as `next-move` with the same tags plus its selection method, seed and
  reason, and its run stores the exact training frames.
- **What each fingerprint covers:** the dataset fingerprint hashes the frame tokens (and
  label version) of the snapshot's whole training pool, the 2,222 frames every subset is
  drawn from, not one subset. The final model's 400 frame tokens are logged as
  `training_frames.json` on the run that registers it, with the method and seed (also
  params `final_method` and `final_seed`) and a `training_frames_fingerprint` tag on the
  model version. The code fingerprint is week 3's hash of the week 1–3 dataset code (the
  files a snapshot fingerprints); `training_code_fingerprint` hashes the week 4 training
  code (labels.py, selection.py, experiment.py, training_flow.py, tracking.py). It is kept
  separate so that week 3's snapshots and `verify` are unaffected.
- **Why, over results as files only:** files would work, but nothing in them answers
  "which data trained this model?" without opening them by hand, and they cover none of
  the posting's "experiment tracking / model registry" line, the one part of the MLOps
  posting only week 4 can show.
- **Why, over a hosted tracker (Weights & Biases, ClearML cloud):** it needs an outside
  account, sends data off the machine, and the README links break if the account lapses.
  That conflicts with the project's local-only rule and with "anyone can rebuild this".
- **Trade-off:** one more service and web page to keep running. Accepted, because that
  page is what an interviewer clicks.
- **Measured:** experiment `curated-vs-random`, one parent run per `train-compare` call with
  1,000 child runs (100 fits each for random, curated and state only, the three ablations,
  and random and curated at C = 0.1 and C = 10). The parent run, all 1,000 child runs and
  the registered model carry snapshot version 2, dataset fingerprint `126ab73b…`, label
  version `next-move-v1`, code fingerprint `213165dc…`, training-code fingerprint
  `fffb63c0…`, git commit and embedder. `next-move` v1 records selection method `random`,
  seed 0, 400 frames (training-frames fingerprint `b354defc…`) and reason "random better:
  95% interval of curated - random (-0.039, -0.006) excludes 0". v2 comes from the
  reproducibility rerun.
- **Say it:** "Every model in the registry carries the snapshot version, a fingerprint of
  the frame pool it was drawn from and of the code, and its run lists the exact 400 frames
  it was trained on, with the seed. The registered model even records why it was trained on
  random frames: the interval excluded zero."

### The model predicts the car's next move, labelled from the CAN bus
- **Decision:** from one front-camera picture (its CLIP vector) plus the car's current
  speed and turn rate, predict what the car does in the next 1.5 s: keep going, slow
  down, stop, turn left or turn right. A "state only" model without the picture is
  reported next to it.
- **Label rules (`next-move-v1`, first match wins):** stop if the speed 1.5 s later is below
  0.5 m/s; turn if the mean yaw rate over the window is at least 0.1 rad/s while moving at
  least 1.0 m/s; slow down if the speed drops by at least 1.0 m/s; otherwise keep going.
  The stop and turn thresholds are week 2's; the 1.0 m/s drop is new.
- **Why:** labels come from the CAN bus for free, so the ~1,900 unlabelled sweep frames can
  be used. That makes the training pool about 4× the budget, so the choice of frames
  actually matters. It is also the camera-only, end-to-end driving idea MotifDrive builds.
- **Alternative rejected:** predicting the scenario tags. Only 404 frames, and the model
  would learn the rules' known mistakes (e.g. at_intersection judged 1/10).
- **Why speed and turn rate as input (owner's decision):** a still picture can't show how
  fast the car is going, so a picture-only model would sit near chance and the
  curated-vs-random comparison would mostly measure noise. End-to-end driving models
  get the vehicle's own state as input too.
- **Changed at the data check, before any training:** the CAN `vehicle_monitor` signal is
  2 Hz with microsecond jitter, so a strict "gap over 0.5 s" rule dropped 1,937 of 2,342
  frames. A gap now means a missing message (consecutive messages more than 0.75 s apart).
  Right turns occur only in scene-0916, so with scene-level folds they could never be both
  trained on and tested; turn_left and turn_right were merged into `turn` (the stored labels
  keep left and right).
- **Trade-off:** current speed alone already predicts a lot (a stopped car tends to stay
  stopped). The state-only baseline shows exactly how much the picture adds, so this
  can't hide behind one number.
- **Measured:** 2,222 labelled front frames, 120 dropped for CAN gaps. Classes: keep_going
  1,270, slow_down 94, stop 580, turn 278 (turn_left 186 + turn_right 92). Balanced
  accuracy: state only 0.61 ± 0.16, random with the picture 0.60 ± 0.14 (mean ± sd over 20
  repeats × 5 folds). No interval was pre-registered for this pair, so it is a description:
  the picture added nothing measurable at this size.
- **Say it:** "The picture alone can't show speed, so I gave the model the car's state,
  as real planners get, and reported a state-only baseline. It scored 0.61 against 0.60
  with the picture, so on 10 scenes the camera adds nothing measurable, and the README
  says so."

### The comparison is fixed before any result is seen
- **Decision:** model (logistic regression on CLIP vectors, C = 1.0), metric (balanced
  accuracy), budget (400 frames), folds (5 × 2 scenes), repeats (20 seeds), the curation
  rule and the interpretation rule ("interval includes 0 → no measurable difference") are
  written in the design before training.
- **Why:** with 10 scenes, small choices can flip the result. Fixing them first is what
  separates an experiment from a search for a nice number. The owner decided an honest
  null result counts as success if explained well.
- **Trade-off:** if a fixed choice turns out poor, the result stays as measured; any later
  change is reported alongside the original.
- **Measured:** random 0.60 ± 0.14, curated 0.58 ± 0.16. Curated − random = -0.022, 95%
  bootstrap interval -0.039 … -0.006 over 100 paired fits. The interval excludes 0, so by
  the rule random is better at this data size, and the registered model was trained on a
  random subset. The difference is less than a sixth of the run-to-run spread. Nothing
  pre-registered was changed after the results.
- **Say it:** "I pre-registered the comparison: metric, budget, folds and the curation
  rule were in the design doc before the first fit. Curated came out slightly worse, -0.022
  with an interval of -0.039 to -0.006, and that is what the README reports and what the
  registry followed."

### Ablation and a sensitivity check, but no tuning
- **Decision (owner, before any result):** two secondary analyses. (1) A curation
  ablation: curated with one step removed at a time (no duplicate removal, no move
  balancing, no rare-scenario preference), each compared with full curated. (2) The main
  comparison rerun with C = 0.1 and C = 10, checking the conclusion is the same as at
  C = 1.0. C is never chosen by its test score.
- **Why:** the ablation answers "which part of curation matters", the question a curation
  team actually acts on. The sensitivity check shows whether the result is an artifact of
  one setting, without the risk of tuning on the test scenes.
- **Alternative rejected:** nested tuning of C inside the training scenes. Legitimate, but
  on 400-frame subsets from 8 scenes the inner choice is noisy and harder to explain.
- **Trade-off:** more comparisons on 10 scenes raise the chance one looks good by luck, so
  they are labelled secondary and can't change the primary conclusion or the registered
  model.
- **Measured (secondary):** ablation minus full curated: no_dedup -0.001 (-0.006 … +0.006),
  no_balance +0.031 (+0.016 … +0.048), no_rare +0.015 (+0.003 … +0.028). Curated scored
  higher with the balancing or the rare-tag step switched off, and removing duplicate
  removal changed nothing measurable. Sensitivity, curated − random: C = 0.1 -0.036 (-0.054
  … -0.019), random better; C = 10 +0.006 (-0.007 … +0.020), no measurable difference. So
  "same conclusion: no": the verdict depends on C, which makes the primary result weak.
- **Say it:** "I didn't tune. Random still won at C = 0.1, but at C = 10 there was no
  measurable difference, so I call the result weak. The ablation showed the class
  balancing step cost 0.031, the opposite of what I expected, and I reported it."

### Curated = near-duplicates dropped, moves balanced, rare scenarios preferred
- **Decision:** curated subsets drop near-duplicates (week 3 rule, cut-off 0.99), take an
  equal share of each next move, and within a move prefer frames with rarer scenario tags.
  Random subsets are uniform. Both use the same budget, seed and fold.
- **Why:** these are the three things a curation team does: remove redundancy, balance
  behaviours, and over-sample rare situations.
- **Trade-off:** balancing uses the labels, which real curation often can't. Here labels
  come free from the CAN bus, so it is realistic for this task.
- **Measured:** training pools of 1,761–1,790 frames per fold; dropping near-duplicates
  removes 82–129 of them (5–7%), leaving 1,632–1,695, far above the 400 budget. Every fold
  keeps all four moves after it, with 42–86 slow_down frames. On this data, curation lost
  to random (-0.022), and the ablation points at the balancing and rare-tag steps. A
  possible reason, not tested: the model already weights classes
  (`class_weight="balanced"`), so balancing the subset as well mainly leaves fewer and less
  varied frames of the common moves.
- **Say it:** "My curation rule is what a curation team does, and on this data it lost to
  random by 0.022. The ablation says the balancing step cost the most; my next test would
  be balancing without class weights."

### Scene-level folds and paired differences
- **Decision:** train and test never share a scene; curated and random are compared on the
  same seed and fold, and the difference gets a 95% bootstrap interval.
- **Why:** frames from one scene look alike, so a random frame split would leak and
  inflate both scores. Pairing removes fold-to-fold noise from the comparison.
- **Trade-off:** the bootstrap covers subset-selection variance (which 400 frames are
  drawn), not scene variance: the 20 repeats of a fold share its two test scenes, and there
  are only 10 scenes. Classes cluster in a few scenes (stop in 0553, 0757 and 1100), so some
  folds test few frames of a class; the fold that tests scene-0916 and scene-1077 has only
  3 slow_down test frames.
- **Measured, by scenario** (pooled balanced accuracy on test frames carrying the tag,
  state only / random / curated; no intervals, so descriptive): at_intersection 0.57 / 0.63
  / 0.63, cyclist 0.73 / 0.67 / 0.53, night 0.93 / 0.96 / 0.97, pedestrian_in_path 0.43 /
  0.46 / 0.45, pedestrian_on_crosswalk 0.56 / 0.66 / 0.68. The motion tags partly coincide
  with the labels by construction: stopped and first_in_line are 0.50 for all three (554 of
  576 stopped frames are labelled stop), turning_left 0.32 / 0.34 / 0.36, turning_right 0.29
  / 0.50 / 0.50. Below the 30-frame floor, reported as too few: cut_in 13, ego_lane_change
  6, hard_braking 17.
- **Say it:** "Train and test never share a scene. The interval only covers which 400
  frames were picked, not which scenes, because the 20 repeats share a fold's test scenes;
  with 10 scenes that is the honest limit, and the README says so."

### A local open VLM on the GPU, not an API
- **Decision:** a small open vision-language model, pinned to an exact revision, runs in its
  own GPU-only Docker service on the GTX 1650 Ti (4 GB).
- **Why, over the Claude API:** free, no pictures leave the machine, and a pinned revision
  gives the same answers on a rerun. A hosted model can change under you. The API would
  give stronger answers; the write-up says so.
- **Why, over the CPU:** the design assumed the CPU would take hours for 404 pictures. The
  CPU was not timed; on the GPU the full run took 1 h 56 min.
- **How the model was chosen:** a timed check of three candidates on the same 10 pictures
  (full 1600×900, greedy decoding, the frozen prompt), before the full run:

  | Model @ revision | Loaded as | Peak GPU memory | s / picture (mean of 10) | Parseable |
  | --- | --- | --- | --- | --- |
  | Qwen/Qwen3.5-0.8B @ 2fc06364 (chosen) | fp16 | 1.87 GiB | 16.8 (15.3–18.1) | 10/10 |
  | Qwen/Qwen3-VL-2B-Instruct @ 89644892 | 4-bit NF4 (fp16 is 4.26 GB) | 1.91 GiB | 32.7 (32.4–33.2) | 10/10 |
  | HuggingFaceTB/SmolVLM-500M-Instruct @ 753c1752 | fp16 | 1.27 GiB | 13.0 (12.6–13.8) | 0/10 |

  Qwen3.5-0.8B fits without quantization, is twice as fast as the 2B model, answered 10/10
  in valid JSON and called night right on all 10. The 2B model said yes to congestion and
  first_in_line on the same picture, which contradict each other by the prompt's own
  definitions. SmolVLM copied the answer template ("yes or no") on every picture. All three
  are Apache-2.0; gated models and models that run code from the Hub were excluded.
- **Trade-off:** a model that fits in 4 GB is weak, and the separate CUDA image adds setup.
  The main image and CI stay CPU-only and fast. Transformers' downloadable attention
  kernels are switched off (they are unpinned code and failed to compile in the slim
  image), so the built-in, slower path is used; the times above already include that.
- **Measured:** full run `Qwen/Qwen3.5-0.8B@2fc06364+p83a913fc` (prompt hash 83a913fc,
  frozen before the run and before any judging): 404 of 404 answered, 0 unparseable, 1 h 56
  min (about 17 s per picture); a rerun skipped all 404 in 16 s. Yes counts out of 404:
  night 199, at_intersection 71, congestion 26, cyclist 7, first_in_line 1,
  pedestrian_in_path 1, pedestrian_on_crosswalk 1, rain 0.
- **Say it:** "I served a 0.8B VLM on a 4 GB laptop GPU in its own container, pinned to a
  model revision, picked by a timed check of three candidates, and measured it against human
  judgements instead of trusting it."

### VLM answers are measured, not trusted
- **Decision:** VLM answers are stored as tags with their own source and version, and
  compared (1) with the owner's week 2 judgements and (2) on about 40 pictures where VLM
  and rules disagree, judged by the owner with a blind second judge.
- **Why:** the week 2 judgements only cover cases where the rules fired, so they show
  precision but not misses. Judging the disagreements shows what each method gets right
  that the other misses, at the cost of 40 pictures instead of all 404.
- **Trade-off:** disagreements are a biased sample; they compare the methods where they
  differ, not their overall accuracy. The write-up says so.
- **Measured:**
  - Against the week 2 judged rule hits (VLM agrees with the owner): night 10/10, rain
    10/10, at_intersection 7/10, pedestrian_in_path 1/10, pedestrian_on_crosswalk 0/2,
    cyclist 1/1, congestion 3/3, first_in_line 0/10. Where the owner had judged the hits
    wrong (rain, congestion, most at_intersection), the VLM agrees by saying no; where they
    were right (first_in_line, pedestrian_in_path), it mostly says no.
  - Agreement with the rules on all 404 (no ground truth): night 313, rain 404,
    at_intersection 279, pedestrian_in_path 351, pedestrian_on_crosswalk 265, cyclist 362,
    congestion 378, first_in_line 338.
  - 542 (picture, tag) disagreements; 40 sampled, stratified by tag (rain has none: both say
    no on all 404). The owner judged them without knowing which side said yes; Claude (the
    owner's coding assistant) judged the same 40 blind and independently. They agreed on
    38 of 38 where both gave a yes/no (Claude said "can't tell" on 2 the owner marked yes);
    the owner's answers are final. **Rules right 29/40, VLM right 11/40.** Per tag (rules
    right / VLM right of n): at_intersection 4/2 of 6, congestion 6/0 of 6, cyclist 2/4 of
    6, first_in_line 6/0 of 6, night 6/0 of 6, pedestrian_in_path 3/2 of 5,
    pedestrian_on_crosswalk 2/3 of 5.
  - The VLM over-tags night (199/404: all 121 night-scene pictures plus many daytime
    ones, 39 of 41 in scene-0757, which is not one of the three night scenes: only their
    nuScenes descriptions say "Night") and rarely says yes to pedestrians, cyclists or
    first in line.
- **Say it:** "Where the VLM and the rules disagreed, the owner sided with the rules 29
  times out of 40. The 0.8B model calls daytime pictures night (all 6 judged night
  disagreements, and most of the daytime scene-0757) and almost never sees pedestrians, though it beat the rules on cyclists, 4 of 6. It stays a measured second
  opinion, not a replacement."

## Presentation

### A results table first, and one screenshot with real camera images

- **Decision:** the README opens with a seven-row "Results at a glance" table, each row
  linking to the section with the full output and its limits, followed by one screenshot of
  the search UI that shows real nuScenes camera frames, credited and under CC BY-NC-SA 4.0.
- **Why:** a reviewer reads the top of a README for about 30 seconds; the measured results,
  including the negative ones, are the strongest evidence, and a picture of real driving
  frames with their tags shows what the tool does faster than any paragraph.
- **Alternative:** a screenshot of the Coverage page (charts only), which would have kept
  the repository entirely free of nuScenes images, as it was through week 4.
- **Trade-off:** the repository now holds one image with nuScenes pixels. The licence allows
  that for non-commercial use with credit and the same licence, and the README's licence
  section says exactly which file it is; all other images and data stay out of git.
- **Say it:** "I kept the dataset out of the repo except one credited screenshot, because a
  reviewer should see the tool working in the first ten seconds."
