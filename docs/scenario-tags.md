# Scenario tags

*Part of [Driving Scenario Miner](../README.md). All numbers are measured on nuScenes mini.*

`scenario-miner tag` gives every sample (one moment, every 0.5 s) zero or more of 14 tags.
Each tag is a short rule that joins the HD map, the ego car's CAN signals and the labelled 3D
boxes, in the car's own frame (x forward, y left, metres). Every rule, threshold and known
limit is written down in [docs/taxonomy.md](taxonomy.md); every tag row stores the
numbers that fired it.

**How precision was measured.** `scripts/contact_sheets.py` draws up to 10 random hits per
tag (all 18 for `cut_in`) as labelled front-camera images; the sheets are generated locally
and stay out of git (nuScenes images are CC BY-NC-SA), only the numbers are committed. I
judged all 125 hits by eye: right, wrong, or "can't tell from the image" (left out). An AI
model judged the same hits as a second judge. For 13 of the 14 tags it judged blind, without
seeing my answers; on those, where both gave a yes/no answer, we agreed on 71 of 85 (84%)
before any discussion. For `at_intersection` the model saw my first answers before judging,
so those pairs are not independent (2 of 9 agreed; 73 of 94 over all 14 tags). I then
re-checked every disagreement; the table shows my final labels. The CAN-based tags (stopped,
turning, hard braking) were judged from camera images, which cannot show a speed, yaw rate
or deceleration: for them "correct" means the images are consistent with the tag. Samples
are small, so read each number as a rough estimate. Recall is not measured (there is no
ground truth for what the rules miss).

| Tag | What it means | Hits on mini (of 404) | Judged correct |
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

## Coverage

Facts from `GET /coverage` on mini (also on the UI's Coverage page, which also lists the
tags with no hits, `rain` and `congestion`, and draws the similarity histogram):

- **CAN data covers all 404 samples**, so no CAN-based tag is missing for lack of signals.
- **Neighbouring frames are very similar to CLIP:** over 2,364 pairs of consecutive
  keyframes from the same camera, the cosine similarity has median 0.933, 90th percentile
  0.987 and 99th percentile 0.996, and 913 pairs (39%) are above 0.95. The coverage report
  still counts pairs above 0.95 as a fixed reference line (week 2's provisional value), but
  frames are **marked** as near-duplicates at **0.99**, the cut-off chosen by eye (see
  [Near-duplicates](near-duplicates.md)); 170 pairs (7%) are at or above 0.99. The
  distribution fits the top 5 search hits often being one scene.
- **Tags are concentrated in a few scenes:** all 16 `turning_right` hits come from one car
  park (scene-0916), all `cut_in` and `hard_braking` hits from scene-0103, and 41 of the 67
  `first_in_line` hits from scene-0553. Ten scenes cannot show how common a situation is in
  general, only that the rules find it.
- **Some tags overlap by construction:** every `first_in_line` sample is also `stopped`
  (67 / 67), and `night` (108 samples, 27%) comes from just three scenes.
