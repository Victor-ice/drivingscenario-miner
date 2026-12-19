# Search quality

*Part of [Driving Scenario Miner](../README.md). All numbers are measured on nuScenes mini.*

A small qualitative check on nuScenes mini: 8 queries, `channel=CAM_FRONT`, top 5 hits
each (40 hits), every hit judged by eye from the camera image by me. The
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
