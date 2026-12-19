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
vision-language model's tags against the rules and the owner's judgements.

## Results at a glance

All numbers are measured on nuScenes mini (10 scenes, 404 moments, 2,424 camera frames);
each links to the section with the full output and its limits.

| Area | Result |
| --- | --- |
| [Search](#search-quality) | CLIP text search over every camera frame. Scene-level concepts work (construction, trucks, parking lots: 5 / 5 relevant in the top 5); small objects and actions do not ("a cyclist riding a bicycle": 0 / 5), which is why the tags below exist. |
| [Scenario tags](#scenario-tags) | 14 tags computed from the HD map, CAN bus and 3D boxes. The owner judged 125 hits by eye: of the tags with 9–10 judged hits, six were right on 9 / 10 or better, four broken rules were found and fixed (`cut_in` was right on only 2 of 18), and `at_intersection` (1 / 10) is a documented limit. |
| [Pipeline](#pipeline-demo) | One Prefect command processes two data drops with a real database outage injected: two failed attempts, success on the third, an alert when retries run out. Each drop saves a snapshot that `verify` rebuilds exactly (705 / 705 tags). |
| [Near-duplicates](#near-duplicates) | Cut-off 0.99, chosen from 40 owner-judged frame pairs; no band met the rule fixed in advance, so the cautious setting won. |
| [Training data](#training-data-experiment) | Pre-registered curated vs random training data (5 scene folds × 20 seeds): random 0.60, curated 0.58 balanced accuracy, difference −0.022 (95% interval −0.039 … −0.006), so **random was better at this data size**. Speed and turn rate alone scored 0.61: the picture added nothing measurable. |
| [VLM tags](#vlm-tags) | A local 0.8B vision-language model on a 4 GB GPU tagged all 404 front pictures. On 40 owner-judged pictures where it and the rules disagree, the **rules were right 29 times and the VLM 11**. |
| MLOps | Every fit is tracked in MLflow; the registered model records its snapshot, its exact 400 training frames, its seed and code fingerprints. CI runs the unit tests, the pipeline with an outage, and the training flow on small test data. |

![Search UI: the query "construction zone" returns five frames of scene-0061, each with its camera, CLIP score, scenario tags and object counts](docs/img/search-ui.png)

*The Streamlit search page for "construction zone": each hit shows its scene, camera, CLIP
score, scenario tags and labelled object counts. Camera images from
[nuScenes](https://www.nuscenes.org/) (© Motional), CC BY-NC-SA 4.0.*

> **Status: all 4 weeks done.** Ingest, embeddings, search, rule-based scenario tags, a
> coverage report and a Streamlit UI (weeks 1–2); a Prefect pipeline over data drops with
> retries, alerts, near-duplicate marking and verifiable dataset snapshots (week 3); a
> pre-registered curated-vs-random training data experiment tracked in MLflow, and VLM tags
> measured against the rules (week 4: [Training data experiment](#training-data-experiment),
> [VLM tags](#vlm-tags)).

## Pipeline demo

One command processes two drops of recordings through a Prefect flow (ingest → embed → tag →
mark near-duplicates → snapshot), with a real database outage injected in the middle:

```bash
docker compose run --rm pipeline scenario-miner demo --inject-outage
```

Run it after the [Quick start](#quick-start)'s clone and download steps; Compose starts the
database, the Prefect server, toxiproxy and the alert inbox itself. If the database already
holds data, run `scenario-miner reset-demo --yes` first (it keeps the embedding cache, but
also deletes the [VLM answers](#vlm-tags), which take about 2 hours to rebuild on the GPU).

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

## Training data experiment

Does a curated training set beat a random one of the same size? One command runs the whole
comparison as a Prefect flow (`train_compare`, on the dashboard at http://localhost:4200) and
logs every fit to MLflow. It trains on the latest snapshot, so run the
[pipeline demo](#pipeline-demo) first:

```bash
docker compose up -d mlflow prefect-server
docker compose run --rm pipeline scenario-miner train-compare
```

Real output on nuScenes mini (same laptop, CPU only; 2 min 19 s wall clock including
container start; Compose's container-status lines are left out):

```
scenario-miner train-compare
  snapshot v2 (code 213165d) · 2,222 front frames · 10 scenes · labels next-move-v1
  budget 400 frames · 5 scene folds · 20 repeats · logistic regression on CLIP + speed + yaw rate
                 balanced accuracy (mean ± sd over repeats x folds)
  state only (no picture)  0.61 ± 0.16
  random         0.60 ± 0.14
  curated        0.58 ± 0.16      difference -0.022 (95% interval -0.039 … -0.006)
  result: random better
  secondary: ablation vs curated   no_dedup -0.001 (-0.006 … +0.006)  no_balance +0.031 (+0.016 … +0.048)  no_rare +0.015 (+0.003 … +0.028)
  secondary: C = 0.1 / 10           difference -0.036 (-0.054 … -0.019) / +0.006 (-0.007 … +0.020)   same conclusion: no
  by scenario (pooled balanced accuracy; tags with at least 30 tagged test frames):
                             state_only      random     curated
    at_intersection                0.57        0.63        0.63
    cyclist                        0.73        0.67        0.53
    first_in_line                  0.50        0.50        0.50
    night                          0.93        0.96        0.97
    pedestrian_in_path             0.43        0.46        0.45
    pedestrian_on_crosswalk        0.56        0.66        0.68
    stopped                        0.50        0.50        0.50
    turning_left                   0.32        0.34        0.36
    turning_right                  0.29        0.50        0.50
  below the floor, not reported: cut_in, ego_lane_change, hard_braking
  final model: random on 400 frames (random better: 95% interval of curated - random (-0.039, -0.006) excludes 0)
  frames with inherited tags: 1,792 · carrying none: 430 · dropped for missing CAN: 120
  MLflow: http://localhost:5000/#/experiments/1   model registered: next-move v1
```

A second run, in a new process, printed every number identically. Only the last line
differed (`next-move v2`), because the registry already held v1. The final model's training
frames (see MLflow below) were added to what MLflow records after this run; MLflow was then
emptied and both runs repeated, and they printed exactly the output above again (v1, then
v2).

**The task.** From one front-camera picture (its CLIP vector) plus the car's current speed
and yaw rate from the CAN bus, predict what the car does in the next 1.5 s: keep going, slow
down, stop or turn. The labels (`next-move-v1`) come from the CAN bus too, so the camera
sweeps between keyframes can be used: 2,222 front frames in all, after 120 were dropped for
a gap in the CAN data. Classes: keep_going 1,270 · stop 580 · turn 278 · slow_down 94. Left
and right turns are merged into `turn`, because right turns occur in only one scene
(scene-0916): with scene-level folds they could never be both trained on and tested. Speed
and yaw rate are inputs because a still picture cannot show speed; real driving models get
the car's own state too. The label rules are in
[docs/design-decisions.md](docs/design-decisions.md#training-data-and-vlm-tags-week-4-with-the-numbers-measured-on-nuscenes-mini).

**The comparison was fixed before any result was seen.** Everything below was written in the
[week 4 design](docs/superpowers/specs/2026-12-17-week4-design.md) and
[plan](docs/superpowers/plans/2026-12-17-week4.md) and pinned in code before the first fit,
and nothing changed afterwards (the pool size is the one number measured later):

- **Model:** logistic regression (scikit-learn, `C = 1.0`, class-balanced weights) on the
  512 CLIP numbers plus speed and yaw rate. No tuning.
- **Budget:** 400 training frames per fit. (Measured afterwards: the pool held 1,761–1,790
  frames per fold.)
- **Random:** 400 frames drawn uniformly from the pool. **Curated:** drop near-duplicates
  (week 3's rule, cosine ≥ 0.99), take an equal share of each next move, and within a move
  prefer frames carrying rarer scenario tags.
- **Folds and repeats:** 5 folds of 2 scenes each (by sorted name), so train and test never
  share a scene; 20 seeds per fold. Curated and random use the same seed and fold, which
  gives 100 paired differences.
- **Metric:** balanced accuracy (the mean recall over the four moves; chance is 0.25),
  because keep_going dominates and plain accuracy would reward always predicting it. The
  paired difference gets a 95% bootstrap interval (10,000 resamples, seed 0).
- **Baseline:** "state only", the same model on speed and yaw rate alone, trained on the
  random subsets, to show how much the picture adds.
- **Interpretation rule:** if the interval includes 0, "no measurable difference at this data
  size"; if it excludes 0, the better method wins and is the one registered.

**Result: random is better than curated at this data size.** Curated − random is -0.022
balanced accuracy, and its 95% interval (-0.039 … -0.006) lies entirely below 0, so by the
pre-registered rule random wins. The difference is small: less than a sixth of the
run-to-run spread (sd 0.14–0.16). The interval only covers part of the uncertainty; see the
limits below. Following the same rule,
the registered model `next-move` v1 was trained on a random 400-frame subset of all 10
scenes.

**The picture added nothing measurable.** The state-only model scored 0.61 ± 0.16, the same
as random with the picture (0.60 ± 0.14). No interval was pre-registered for this
comparison, so it is a description rather than a test. It says most of what this model
predicts comes from the car's own speed and yaw rate, and one frame's CLIP vector adds
little at this size.

**Secondary analyses**, fixed before any result. They are labelled secondary because more
comparisons on 10 scenes raise the chance that one looks good by luck; none of them changes
the result above or the registered model.

- **Curation ablation** (the curated rule with one step removed, minus full curated):
  without near-duplicate removal -0.001 (-0.006 … +0.006), no measurable difference, which
  fits the 0.99 cut-off removing only 82–129 frames (5–7%) of a fold's pool. Without class
  balancing +0.031 (+0.016 … +0.048) and without the rare-tag preference +0.015 (+0.003 …
  +0.028): curated
  scored *higher* with either step switched off. So the two steps meant to help are the
  ones that cost score here. A possible reason, not tested: the model already weights the
  classes (`class_weight="balanced"`), so balancing the subset as well mainly leaves fewer
  and less varied frames of the common moves.
- **Sensitivity to C** (a check, not tuning; `C = 1.0` stays primary): at C = 0.1 the
  difference is -0.036 (-0.054 … -0.019), random better again; at C = 10 it is +0.006
  (-0.007 … +0.020), no measurable difference. The output says "same conclusion: no": the
  direction holds at two of the three settings, but the verdict depends on the
  regularisation, one more reason to read it as weak.

**By scenario.** Each number pools all runs of a method on the test frames carrying the tag.
There are no intervals, so differences between columns are descriptive only.

- `night` is easy for every method (0.93–0.97), the state-only model included, so it
  reflects how predictable those three scenes' moves are from speed and yaw rate, not the
  night picture.
- `cyclist` shows the largest curated − random gap: curated 0.53, random 0.67, state only
  0.73.
- The motion tags partly coincide with the labels by construction, so their numbers say
  little. `stopped` and `first_in_line` come from the same speed signal as the labels: of 576
  frames tagged stopped, 554 are labelled stop (344 of 360 for first_in_line), and 0.50 for
  every method fits predicting stop for all of them and missing the few where the car pulls
  away. `turning_left` and
  `turning_right` overlap the `turn` label in the same way.
- `cut_in` (13 frames), `ego_lane_change` (6) and `hard_braking` (17) are below the 30-frame
  floor and are reported as too few.

**Limits.**

- **10 scenes.** The result may not generalise; a different set of scenes could change it.
- **The interval covers subset selection, not scenes.** It measures how much the result
  moves with *which* 400 frames are drawn. The 20 repeats in a fold share the same two test
  scenes, and there are only 10 scenes, so scene-to-scene variation is not in the interval.
- **Few slow-downs.** The fold that tests scene-0916 and scene-1077 has only 3 slow_down test
  frames, so its slow_down recall rests on 3 frames.
- **The state-only baseline matches the full model**, so this experiment compares two ways
  of choosing training data for a model whose picture input added nothing measurable.
- **Motion tags** (stopped, turning_*) partly coincide with the labels by construction.
- **Labels** come from a 2 Hz CAN signal over 1.5 s, and left and right turns are merged.

![MLflow parent run of train-compare: the recorded metrics (random 0.602, curated 0.580, state only 0.612, difference -0.022 with interval -0.039 to -0.006) and the start of the lineage tags](docs/img/mlflow-metrics.png)

![The same run's parameters (budget 400, 5 folds, seeds 0-19, cut-off 0.99, logistic regression C=1.0, final method random, seed 0, 400 frames), lineage tags (label version, code and training-code fingerprints, git commit, embedder) and the registered model next-move v1](docs/img/mlflow-params-tags.png)

*The `train-compare` parent run in MLflow: its metrics (top) and its parameters, lineage tags
and registered model (bottom).*

**MLflow.** The experiment `curated-vs-random` holds one parent run per `train-compare` call
with 1,000 child runs: 100 fits each for random, curated and state only, the three
ablations, and random and curated at C = 0.1 and C = 10. Each child run logs `method`,
`seed`, `fold`, `C`, `n_train` and its metrics. The parent run, every child run and the
registered model `next-move` carry the same lineage tags:

- `snapshot_version` and `dataset_fingerprint`: a hash of the frame tokens and label version
  of the snapshot's whole training pool (2,222 frames), the pool every subset is drawn from;
- `code_fingerprint`: week 3's hash of the week 1–3 dataset code (the same one a snapshot
  stores), and `training_code_fingerprint`: a hash of the week 4 training code (labels,
  selection, experiment, flow and tracking modules);
- `git_commit`, `label_version` and `embedder`.

The run that registers the model also stores its exact training frames: `training_frames.json`
lists the 400 frame tokens with the selection method and seed (seed 0), and the run has
`final_method` and `final_seed` params. The model version is tagged with its selection method,
seed and reason and a `training_frames_fingerprint` of those 400 frames. The link above is for
a local run: MLflow stores everything in a Docker volume on the machine that ran it, and
rerunning `train-compare` recreates the runs with the same numbers (as the second run above
did).

## VLM tags

Can a small open vision-language model (VLM), running on the laptop's 4 GB GPU, tag the
pictures as well as the rules? It answers yes or no for the eight tags one picture can show:
`night`, `rain`, `at_intersection`, `pedestrian_in_path`, `pedestrian_on_crosswalk`,
`cyclist`, `congestion` and `first_in_line`. Motion tags (stopped, turning, hard braking,
lane change, cut-in) need speed or several frames, so they are left out.

```bash
docker compose --profile vlm run --rm vlm scenario-miner vlm-tag   # GPU service, ~2 h for 404 pictures
docker compose run --rm pipeline scenario-miner vlm-report
```

`vlm-report` reads the owner's judging files from `.superpowers/` (local, never committed,
like all nuScenes images and judging sheets). Real output:

```
model Qwen/Qwen3.5-0.8B@2fc06364 · prompt 83a913fc · 404 front pictures
agreement with owner on judged rule hits: night 10/10 · rain 10/10 · at_intersection 7/10 · pedestrian_in_path 1/10 · pedestrian_on_crosswalk 0/2 · cyclist 1/1 · congestion 3/3 · first_in_line 0/10
VLM and rules say the same on: night 313/404 · rain 404/404 · at_intersection 279/404 · pedestrian_in_path 351/404 · pedestrian_on_crosswalk 265/404 · cyclist 362/404 · congestion 378/404 · first_in_line 338/404
pictures x tags where VLM and rules disagree: 542
where VLM and rules disagree (owner-judged): rules right 29/40 · VLM right 11/40
```

**The model.** `Qwen/Qwen3.5-0.8B`, pinned to revision `2fc06364715b967f1860aea9cf38778875588b17`,
in fp16, in its own GPU-only Compose service built from the same Dockerfile with CUDA torch
(the main image and CI stay CPU-only). It was chosen by a timed check of three candidates on
the same 10 pictures:

| Model | Fits in 4 GB as | Peak GPU memory | Seconds per picture | Parseable answers |
| --- | --- | --- | --- | --- |
| Qwen/Qwen3.5-0.8B (chosen) | fp16 | 1.87 GiB | 16.8 | 10 / 10 |
| Qwen/Qwen3-VL-2B-Instruct | 4-bit (fp16 needs 4.26 GB) | 1.91 GiB | 32.7 | 10 / 10 |
| HuggingFaceTB/SmolVLM-500M-Instruct | fp16 | 1.27 GiB | 13.0 | 0 / 10 (copied the answer template) |

The 0.8B model fits without quantization and is twice as fast as the 2B model; the 2B model
also gave self-contradictory answers on one picture (congestion and first in line at once).
One prompt asks all eight questions, each worded like the week 2 rule, and asks for JSON.
The prompt (hash `83a913fc`) was frozen before the full run and before any judging; a
changed prompt would be a new version. The full run answered 404 of 404 pictures with 0
unparseable in 1 h 56 min, and a rerun skips answered pictures. Answers are stored as tags
with `source = 'vlm'` and version `Qwen/Qwen3.5-0.8B@2fc06364+p83a913fc`; the rule tags are
untouched.

**Three measurements.** VLM answers are not ground truth; only the owner's judgements are.

1. **Against the week 2 judgements** (line 2). These are the pictures where the rules fired
   (some under the earlier `rules-v1`), judged by the owner in week 2, so they only measure
   the precision of rule hits. Where the owner judged most hits wrong (rain 0/10, congestion
   0/3, at_intersection 1/10), the VLM agrees by saying no. Where the hits were right
   (first_in_line 10/10, pedestrian_in_path 9/10), it mostly says no and disagrees.
2. **Overall agreement with the rules** (line 3), on all 404 pictures. No ground truth, so
   this is agreement only. Rain agrees 404/404 because both say no everywhere.
3. **Where the VLM and the rules disagree** (line 5). Of 542 (picture, tag) disagreements,
   40 were sampled, stratified by tag with a fixed seed, and drawn on contact sheets
   (`scripts/vlm_sheets.py`). The owner judged them blind to which side said yes. Claude
   (the owner's coding assistant) judged the same 40 blind and independently as a second
   judge; they agreed on 38 of 38 where both gave a yes/no (Claude answered "can't tell" on
   2 that the owner marked yes). The owner's answers are final.

| Tag | Disagreements judged | Who said yes | Rules right | VLM right |
| --- | --- | --- | --- | --- |
| at_intersection | 6 | rules 3, VLM 3 | 4 | 2 |
| congestion | 6 | VLM | 6 | 0 |
| cyclist | 6 | rules | 2 | 4 |
| first_in_line | 6 | rules | 6 | 0 |
| night | 6 | VLM | 6 | 0 |
| pedestrian_in_path | 5 | rules | 3 | 2 |
| pedestrian_on_crosswalk | 5 | rules | 2 | 3 |
| rain | 0 | (no disagreements) | – | – |
| **all** | **40** | | **29** | **11** |

What this shows:

- **The rules were right more often where the two differ: 29 of 40 against 11.**
- **The VLM over-tags night.** It said yes on 199 of 404 pictures: all 121 pictures of the
  three night scenes, plus many daytime ones (39 of 41 in scene-0757, which is not one of
  the three night scenes: only their nuScenes descriptions say "Night"). All 6 judged night
  disagreements were daytime pictures it called night.
- **It rarely says yes to small things.** Pedestrian in path 1, pedestrian on crosswalk 1,
  cyclist 7 and first in line 1 yes out of 404. Where the rules said first in line and the
  VLM did not, the rules were right 6 of 6.
- **It said congestion 26 times where the rules never fire**; all 6 judged were wrong.
- **Where it beat the rules:** cyclist (4 of 6) and pedestrian on crosswalk (3 of 5), the two
  tags week 2 could mostly not judge from the picture (9 and 8 of 10 "can't tell").

**Limits.**

- **The 40 disagreements are a biased sample.** They compare the two methods where they
  differ, not their overall accuracy, and 5–6 pictures per tag is a rough estimate.
- **A 0.8B model on a 4 GB GPU.** A larger model might do better; on this GPU the 2B model
  needed 4-bit and twice the time per picture. With the frozen template, the smallest
  candidate (SmolVLM-500M) gave no usable answer.
- **The week 2 judgements only measure precision of rule hits**, never what the rules miss.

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
docker compose run --rm api pytest -m training   # train-compare end to end on fixture data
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
included) or tags change. Another CI step runs `train-compare` end to end on the synthetic
data with a tiny budget, 2 folds and MLflow writing to a temporary local store
(`pytest -m training`). The VLM needs a GPU, so CI tests its parsing, storage and report
with a fake model; the real model and the real comparison run only locally, and their
recorded output is above.

## Roadmap

- [x] **Week 1:** ingest, CLIP frame embeddings, text search API, Docker Compose, CI
- [x] **Week 2:** scenario taxonomy and 14 rule-based tags from HD map + CAN bus + 3D boxes,
  owner-judged precision, coverage and redundancy report, tag filters in search, Streamlit
  UI
- [x] **Week 3:** Prefect pipeline over data drops (ingest → index → tag → near-duplicates →
  snapshot) with retries, fault injection and alerts; verifiable dataset snapshots;
  embedding cache; near-duplicates marked at an owner-judged cut-off; pipeline in CI
- [x] **Week 4:** curated vs random training data at equal size (pre-registered, Prefect
  flow, MLflow tracking and model registry), a local VLM's tags measured against the rule
  tags and owner judgements, results write-up

## Data license

nuScenes is licensed under CC BY-NC-SA 4.0 for non-commercial use. No nuScenes data is
stored in this repository, except the camera frames visible in the search-UI screenshot
(`docs/img/search-ui.png`), which is shared under the same CC BY-NC-SA 4.0 licence with
credit to nuScenes (© Motional).
