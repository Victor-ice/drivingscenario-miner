# Pipeline demo

*Part of [Driving Scenario Miner](../README.md). All numbers are measured on nuScenes mini.*

One command processes two drops of recordings through a Prefect flow (ingest → embed → tag →
mark near-duplicates → snapshot), with a real database outage injected in the middle:

```bash
docker compose run --rm pipeline scenario-miner demo --inject-outage
```

Run it after the [Quick start](../README.md#quick-start)'s clone and download steps; Compose starts the
database, the Prefect server, toxiproxy and the alert inbox itself. If the database already
holds data, run `scenario-miner reset-demo --yes` first (it keeps the embedding cache, but
also deletes the [VLM answers](vlm-tags.md), which take about 2 hours to rebuild on the GPU).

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
  noisier (see [Near-duplicates](near-duplicates.md)).
- **Snapshots v1 and v2** each record the code fingerprint (`code 213165d`), rules version
  and embedding model; `verify` (below) rebuilds v2's tags and checks them against the
  snapshot.

![Prefect dashboard: the drop 2 run with the injected outage, all five steps completed](img/prefect-dashboard.png)

The drop 2 run in the Prefect dashboard (http://localhost:4200; each summary above prints
the link to its run). The long `index_new_frames` bar is the outage: Prefect draws all
attempts of a step as one bar, and that step ran 3 times (two failed, the third
succeeded) before the other steps ran. The attempts are listed under the run's **Task
Runs** and **Logs** tabs.

## Verify a snapshot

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

## Snapshots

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

## The alert when retries run out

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

## Notes on the demo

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
- **Near-duplicate cut-off 0.99**, chosen after I judged pairs by eye; no
  similarity band met the planned 90% rule (see [Near-duplicates](near-duplicates.md)).
