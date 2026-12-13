# Driving Scenario Miner — Week 2 Design: Scenario Tags and Coverage

Date: 2026-12-12
Status: approved and implemented (week 2). Kept as written; where it differs, the code
and docs/taxonomy.md win (e.g. tag rows are now `rules-v2`, after the owner-judged fixes).

## Intent

Turn the week 1 frame search into a scenario-mining tool. Week 2 adds a written driving-
situation **taxonomy**, **tags** computed for every sample by joining the HD map, the ego
car's pose and CAN signals, and the 3D boxes, a **coverage and redundancy report**, and a
small **UI** to search with tag filters and read the report.

Why: the project is the owner's portfolio for two openings at MotifDrive (Seoul, camera-only
VLM-based end-to-end driving). Week 2 is the evidence for **Data Analyst (Data Curation &
Scenario Mining)**. That posting asks for: a driving-situation taxonomy (intersection entry,
lane changes, cut-ins, pedestrian interaction, congestion); attributes not present in the
labels, derived by combining HD map, ego pose, detections and vehicle signals (their example:
"was the ego vehicle first in line at the intersection?"); scenario distribution, coverage and
redundancy analysis; Python and SQL; preferred: HD map structures, CAN signals, dashboards,
CLIP/VLM search. Week 3 (MLOps evidence: orchestration, dataset versioning) and week 4
(curated vs random training data, VLM tags measured against these tags) build on it.

The owner learns by having things built and explained, not by writing exercises. Every part
must be explainable in an interview; design choices and measured numbers go into
`docs/design-decisions.md` with a "Say it:" line.

## Goals

- `docs/taxonomy.md`: every tag with a one-line meaning, the exact rule, thresholds, data
  sources, and known limits. This is a deliverable in its own right.
- A `scenario-miner tag` command computes all tags for all samples and stores them.
- Search can be filtered by tags (e.g. text "bus" + `at_intersection`).
- A coverage report: how often each tag occurs, per scene, which tags co-occur, and how
  redundant consecutive frames are.
- A Streamlit UI with two pages: Search (text + camera + tag filters, image grid) and
  Coverage (the report as charts and tables).
- Every tag is checked by eye on real data; the measured precision is in the README.
- CI stays green and needs no dataset; tests cover each tag rule on synthetic data.

## Non-goals (week 2)

- VLM tags (week 4, measured against these tags).
- Orchestration, dataset versioning, experiment tracking (week 3).
- Removing duplicates or building training sets (week 3); week 2 only *measures* redundancy.
- Event-level scenarios with start/end times; tags are per sample (every 0.5 s).
- The full nuScenes trainval split. Everything runs on mini; the code must not assume mini.
- Map rendering in the UI.

## Anti-goals (would make it a failure even if it runs)

- A threshold presented as meaningful without having been looked at on real data.
- Lowering a threshold just to make a rare tag appear. If mini has no hard braking, the
  report says 0 and shows the deceleration distribution.
- Accuracy claims in the README that were not measured, or that hide the sample size.
- The tagging code becoming a black box: each rule must be a short, readable function.

## Constraints

- Everything from week 1 still holds (Windows host, `docker compose` for every command, no
  `make`, Postgres 16 + pgvector, CPU only, no Claude/AI attribution in commits, commit
  email is the owner's GitHub no-reply address).
- Data (read-only mount at `/app/data/nuscenes`), now including:
  - `maps/expansion/{boston-seaport,singapore-onenorth,singapore-hollandvillage,singapore-queenstown}.json`
    (map expansion v1.3). Layers used: `node`, `polygon`, `road_segment` (`is_intersection`),
    `lane`, `ped_crossing`, `stop_line`, `carpark_area`; `connectivity` (lane → incoming /
    outgoing lanes).
  - `can_bus/scene-XXXX_{vehicle_monitor,zoe_veh_info,pose,...}.json`. Used:
    `vehicle_monitor` (~2 Hz: `vehicle_speed`, `brake`, `brake_switch`, `yaw_rate`,
    `left_signal`, `right_signal`, `steering`) and `zoe_veh_info` (~100 Hz:
    `longitudinal_accel`). Units and sign conventions must be verified on real data before
    thresholds are applied (see Builder's calls).
- No new database engine (no PostGIS). Geometry in Python with Shapely.
- No nuScenes devkit (week 1 decision, kept).
- Scene → map: `scenes.location` (e.g. `boston-seaport`) names the map file.
- Some nuScenes scenes have missing or partial CAN data. Tags that need CAN are simply not
  produced for samples without it, and the report counts those samples.

## Approaches considered

| Approach | Trade-off | Verdict |
| --- | --- | --- |
| **A. Python + Shapely + NumPy, own map reader** | ~50 lines to read map polygons; readable, consistent with week 1, shows Python + SQL | **Chosen by the owner** |
| B. nuScenes devkit (`NuScenesMap`, `NuScenesCanBus`) | Less code, but a heavy dependency that hides the data model; reverses a week 1 decision | Rejected |
| C. PostGIS spatial SQL | Impressive SQL, but new DB image, more setup; time-series rules (cut-in, braking) still in Python | Rejected |

## Architecture

```
nuScenes tables ─┐
map expansion ───┤
CAN bus ─────────┼─▶ scenario-miner tag ─▶ tags table ─┬─▶ /search?tags=...   (API)
boxes (annots) ──┤      (rules, Python)                ├─▶ /coverage          (API)
CAM_FRONT images ┘                                     └─▶ Streamlit UI ──▶ API
```

### Schema changes

Ingest must store more of what is already in the nuScenes tables:

- `samples`: add `ego_yaw` (radians, from the LIDAR_TOP ego pose quaternion).
- `annotations`: add `instance_token`, `x`, `y`, `z` (global, metres), `length`, `width`,
  `height`, `yaw` (radians), `attributes` (text array of attribute names, e.g.
  `{vehicle.moving}`), `visibility` (nuScenes visibility level string), `num_lidar_pts`.

New tables:

- `ego_states` — one row per sample, from CAN: `sample_token` (PK), `speed_mps`,
  `long_accel_min` (most negative longitudinal acceleration in a ±0.5 s window, m/s²),
  `yaw_rate` (rad/s, left positive), `brake_pressed` (bool), `left_signal`, `right_signal`
  (bool), `has_can` (bool). Nullable signal columns when CAN is missing.
- `tags` — `sample_token`, `tag`, `source` (`rules` now; `vlm` in week 4), `version`
  (text, e.g. `rules-v1`), `detail` (JSON, the numbers that triggered the tag, e.g.
  `{"instance": "...", "lateral_from": 2.6, "lateral_to": 0.7}`). Primary key
  `(sample_token, tag, source)`. Index on `tag`.
- `frame_similarity` — redundancy measurement: `frame_token` (PK), `prev_frame_token`,
  `cosine` (similarity to the previous keyframe of the same camera in the same scene).

Migration: `init_db` adds missing columns with `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`
and creates new tables, so existing databases (with their CLIP embeddings) upgrade in place.
No Alembic yet (it may arrive with week 3's versioning work).

### Coordinate convention

Rules work in the **ego frame** of each sample: x forward, y left, metres, origin at the ego
pose (LIDAR_TOP keyframe pose, as in week 1). Box centres and map shapes are transformed
from global coordinates with `ego_x, ego_y, ego_yaw`. One helper does this; every rule uses it.

### Map reader (`map_expansion.py`)

Loads one city's JSON, builds Shapely polygons from `polygon` + `node` (with holes), and
exposes: road segments with `is_intersection`, lane polygons with their connectivity, ped
crossings, stop lines (with `stop_line_type`), car park areas. An `STRtree` per layer for
point / nearby queries. Loaded once per city and cached.

### CAN reader (`can_bus.py`)

Reads the per-scene files, aligns them to sample timestamps (nearest message, or a window
for `long_accel_min`), and produces `ego_states` rows.

### Tag rules (`tags/` package)

One small pure function per tag, taking a per-sample context (ego state, boxes in ego frame,
the box tracks of neighbouring samples in the scene, nearby map shapes) and returning
`None` or a `detail` dict. All thresholds live in one module (`tags/thresholds.py`) with a
comment each. `scenario-miner tag` recomputes the `rules` tags: delete all
`source='rules'` rows and insert the new ones in one transaction (so a re-run is clean and
idempotent), stamping `version`.

### Tag definitions (v1, thresholds are starting points to check on data)

| Group | Tag | Rule |
| --- | --- | --- |
| Intersection | `at_intersection` | Ego position lies in a `road_segment` with `is_intersection = true`, **and** in a `lane_connector` polygon, **and** in no `lane` polygon. (Amended 2026-12-12: in singapore-hollandvillage and singapore-queenstown every road segment carries `is_intersection = true`, so the flag alone means "on a road" there. Lane connectors are the map's junction pieces, so being on a connector and not on a lane is the discriminator; the flag is kept as a cross-check.) |
| | `first_in_line` | Ego stopped (`speed_mps < 0.5`), a stop line within 0–15 m ahead and within ±3 m laterally, and no vehicle box centre in the corridor between ego and that stop line (x from 2 m to the line, \|y\| ≤ 1.75 m). |
| Lane change / cut-in | `ego_lane_change` | The lane polygon containing the ego changes between consecutive samples, and the new lane is not an `outgoing` successor of the old one in `connectivity`. `detail` records whether the matching turn signal was on. |
| | `cut_in` | A vehicle-group box track (same `instance_token`) that, within the last 3 s (≤ 6 samples), had \|y\| > 2.0 m and now has \|y\| ≤ 1.0 m, with 0 < x ≤ 30 m, and is not stationary (attribute not `vehicle.parked`). |
| Pedestrians | `pedestrian_in_path` | A pedestrian-group box centre with 0 < x ≤ 20 m and \|y\| ≤ 2.5 m. |
| | `pedestrian_on_crosswalk` | A pedestrian-group box centre inside a `ped_crossing` polygon within 30 m of the ego. |
| | `cyclist` | A `vehicle.bicycle` box with attribute `cycle.with_rider` within 30 m of the ego. (Amended 2026-12-12: nuScenes also gives ridden motorcycles `cycle.with_rider`; those count as motor vehicles, not cyclists.) |
| Congestion | `congestion` | `speed_mps < 2.0`, no stop line within 15 m ahead, and ≥ 3 vehicle-group box centres with 0 < x ≤ 30 m and \|y\| ≤ 5.5 m. |
| Ego driving | `hard_braking` | `long_accel_min ≤ −3.0 m/s²` and `brake_pressed`. |
| | `turning_left` / `turning_right` | \|`yaw_rate`\| ≥ 0.1 rad/s (≈ 6°/s) and speed ≥ 1 m/s; sign gives the side. |
| | `stopped` | `speed_mps < 0.5`. |
| Conditions | `night` | Mean grey-level brightness of the CAM_FRONT image below a threshold chosen from the brightness histogram and checked against the scenes whose description says "Night". |
| | `rain` | Scene description contains "rain" (case-insensitive). Marked in the taxonomy as a weak, description-derived tag with a single scene on mini. |

### Redundancy

`scenario-miner tag` also fills `frame_similarity` from the stored CLIP embeddings (cosine
with the previous keyframe of the same camera and scene). The report shows its distribution
and the share of frames above a "near-duplicate" threshold chosen by looking at pairs on
each side of it. Nothing is deleted.

### API changes

- `GET /search`: new repeatable `tags` parameter. A hit must carry **all** given tags
  (`rules` source). Implemented inside the same SQL statement (keep
  `hnsw.iterative_scan = strict_order`, which matters even more with tag filters).
  Each hit gains a `tags` list.
- `GET /scenarios?tags=...&channel=...&limit=...`: browse samples carrying all given tags
  without a text query, ordered by scene then time, returning the same hit shape (score
  null).
- `GET /tags`: tag names with counts.
- `GET /coverage`: the report as JSON — per-tag counts and share of samples, a tag × scene
  count matrix, tag co-occurrence counts, CAN coverage (samples with/without CAN), and the
  redundancy summary.

### UI (`ui` Compose service, Streamlit)

- New service `ui`, same image, `streamlit run src/scenario_miner/ui/app.py`, published on
  `127.0.0.1:8501`, talks to the API over HTTP (`API_URL=http://api:8000`). It never
  queries the database directly: the API stays the one access layer.
- **Search page:** text box, camera select, tag multi-select. With text: `/search`; with
  tags only: `/scenarios`. Results as an image grid with scene name, score, tags and object
  counts under each image.
- **Coverage page:** tag counts (bar chart), tag × scene heatmap, co-occurrence table, CAN
  coverage, redundancy histogram.

### Validation (on real mini data)

For every tag with hits: a contact sheet of up to 10 random hits (CAM_FRONT plus the
`detail` numbers), judged by eye; precision = correct / judged. **The owner judges every
hit** (owner's decision): the build pauses after the sheets are generated, the sheets come
with a simple judging file (one line per hit: tag, sample, image, `correct: ?`) that the
owner fills in, and only then are thresholds adjusted and the write-up done. The building
agent does not pre-mark the sheets. Results, with sample sizes,
go into a README "Scenario tags" section and `docs/design-decisions.md`. Scene descriptions
are used as a cross-check where they mention a situation (e.g. scene-0796 "car overtaking
us", scenes with "Night", "wait at intersection"). Recall is not claimed (no ground truth).
Thresholds may be adjusted once, from what the contact sheets show; the adjustment and its
reason are recorded.

### Testing

- Unit tests per rule on hand-made contexts (e.g. a pedestrian at x=10, y=1 → in path; at
  y=4 → not).
- Map reader tested on a small synthetic map JSON in the fixture (one intersection road
  segment, two adjacent lanes with connectivity, one crosswalk, one stop line).
- CAN reader tested on small synthetic CAN files in the fixture, including a scene with no
  CAN files.
- Ingest tests extended for the new columns; `init_db` migration tested on a database that
  has the week 1 schema.
- API tests for the `tags` filter, `/scenarios`, `/tags`, `/coverage`.
- UI: a smoke test with Streamlit's `AppTest` against a stub API, if it stays simple;
  otherwise a manual check recorded in the task report.
- CI unchanged apart from new dependencies (`shapely`, `streamlit`).

### Docs

- `docs/taxonomy.md` (new): the taxonomy, per tag: meaning, rule, thresholds, sources,
  limits, measured precision.
- README: architecture diagram updated, new commands (`tag`, the `ui` service), a "Scenario
  tags" section with measured precision and coverage highlights, roadmap updated to the new
  split (week 2 Data Analyst, week 3 MLOps, week 4 curation ablation + VLM tags).
- `docs/design-decisions.md`: new entries (tags table shape, per-sample tags, ego frame,
  own map reader, API as the UI's only access layer, thresholds and what was measured).

## Decided by the owner

- Roadmap split: week 2 = Data Analyst evidence (this doc), week 3 = MLOps evidence, week 4
  = curated vs random training data.
- Download and use the map expansion and the CAN bus expansion (done, verified in place).
- The tag list above.
- Approach A (Python + Shapely, own map reader).
- Agents build and explain; no owner exercises.
- The owner judges every tag hit on the contact sheets themselves (the one place the build
  waits for the owner).

## Builder's calls (changeable)

- Tags per sample, not per event interval.
- One long `tags` table with `source` and `version`, not a column per tag.
- VLM tags moved to week 4.
- Streamlit UI as a separate Compose service calling the API.
- Exact thresholds in the tag table (to be checked on data).
- CAN field units and sign conventions (e.g. whether `vehicle_speed` is km/h, the sign of
  `yaw_rate` and `longitudinal_accel`) are verified on real data — e.g. speed against the
  distance between consecutive ego poses — and documented in `docs/taxonomy.md`.
- `first_in_line` uses any stop line type; traffic-light state is not available.
- Lane membership by point-in-polygon on lane polygons; when the ego is in no lane (car
  park, intersection interior), `ego_lane_change` is not evaluated for that pair.
- **"Vehicle" in `cut_in`, `congestion` and the `first_in_line` corridor** means motor
  vehicles: categories `vehicle.car`, `vehicle.truck`, `vehicle.bus.*`, `vehicle.trailer`,
  `vehicle.construction`, `vehicle.emergency.*`, plus `vehicle.motorcycle` only when it has
  `cycle.with_rider`. Bicycles are excluded (they have their own `cyclist` tag). Boxes with
  attribute `vehicle.parked` never count: parked rows in car parks must not read as
  congestion or block `first_in_line`. Stopped (not parked) vehicles do count, since a queue
  is exactly what congestion and "not first in line" mean.
- **`cut_in` frame and ego lane changes:** past positions of a track (≤ 3 s back) are
  transformed into the *current* sample's ego frame, so the test measures the other
  vehicle's movement relative to where we are now. Samples where `ego_lane_change` fired in
  the same 3 s window are excluded, because our own lane change makes cars in the target lane
  look like cut-ins; the posting treats the two as separate situations. Rule order follows:
  `ego_lane_change` is computed before `cut_in`.
- **`brake_pressed`:** `brake_switch` takes several values (1, 2, 4 on mini), so it is not a
  boolean. The builder derives `brake_pressed` from `brake` (pedal value) and/or
  `brake_switch` after inspecting their values against deceleration, and documents the rule.
- **Contact sheets stay local** (`.superpowers/` or another git-ignored folder): they are
  composites of nuScenes images (CC BY-NC-SA), so only the numbers are committed. The
  README says the sheets are generated locally by a script that is committed.
