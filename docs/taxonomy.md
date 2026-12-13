# Scenario taxonomy (rules-v2)

Fourteen tags, each computed per sample (a 2 Hz keyframe) by a small rule in
`src/scenario_miner/tags/rules.py`. Every number below lives in
`src/scenario_miner/tags/thresholds.py`. Coordinates are in the ego frame: x forward, y left,
metres. "Motor vehicle" means car, truck, bus, trailer, construction or emergency vehicle, or a
motorcycle with a rider; parked vehicles (attribute `vehicle.parked`) never count.

Counts on nuScenes mini (404 samples), after the judging fixes: at_intersection 128,
pedestrian_in_path 52, pedestrian_on_crosswalk 140, cyclist 49, stopped 106, turning_left 33,
turning_right 16, hard_braking 3, rain 0, ego_lane_change 1, cut_in 2, first_in_line 67,
congestion 0, night 108. Before the fixes: pedestrian_in_path 53, rain 40, cut_in 18,
congestion 3 (the others were unchanged).

## How precision was measured

`scripts/contact_sheets.py` drew up to 10 random hits per tag (all 18 for `cut_in`) as
labelled CAM_FRONT images, with an earlier image for motion tags; 125 hits in all. The owner
judged each one by eye as `y` (right), `n` (wrong) or `?` (cannot tell from the image).
Precision is `y / (y + n)`; `?` is left out. An AI model judged the same hits as a second
judge, blind (without seeing the owner's answers) for 13 of the 14 tags: on those 13, where
both gave y/n, they agreed independently on 71 of 85 (84%). For `at_intersection` the model
saw the owner's first answers before judging, so those pairs are not independent (2 of 9
agreed; 73 of 94 over all 14 tags). The owner re-checked every disagreement, and the numbers
below are the owner's final labels, which are the owner's own judgement. Samples are small
(1 to 18 judged hits per tag), so each precision is a rough estimate, not a measurement to
two decimals.

The CAN-based tags (`stopped`, `turning_left`, `turning_right`, `hard_braking`) were judged
from the image at the sample and one about 1 s earlier. An image cannot show a speed under
0.5 m/s, a yaw rate of 0.1 rad/s or a deceleration of 3 m/s^2, so for these tags "judged
correct" means "the images are consistent with the tag", a plausibility check.

Four tags were then changed once each (one threshold or one added condition), because their
wrong hits shared a cause visible in the `detail` numbers. `rules-v1` is the rule set the
owner judged; `rules-v2`, the current version stamped on every tag row, is the rule set after
these four fixes. Precision was **not** re-judged
after a fix; each fix is described by what it does to the judged sample ("removes k of the n
wrong hits, keeps j of the y hits").

| Tag | Judged correct (owner) | Skipped `?` | Fix after judging | Hits on mini before -> after |
| --- | --- | --- | --- | --- |
| at_intersection | 1/10 | 0 | none (no shared cause found) | 128 |
| pedestrian_in_path | 9/10 | 0 | corridor starts at x >= 3.5 m | 53 -> 52 |
| pedestrian_on_crosswalk | 2/2 | 8 | none | 140 |
| cyclist | 1/1 | 9 | none | 49 |
| stopped | 9/9 | 1 | none | 106 |
| turning_left | 10/10 | 0 | none | 33 |
| turning_right | 9/9 | 1 | none | 16 |
| hard_braking | 3/3 | 0 | none | 3 |
| rain | 0/10 | 0 | "after rain" is not rain | 40 -> 0 |
| ego_lane_change | 1/1 | 0 | none | 1 |
| cut_in | 2/18 | 0 | vehicle heading within 30 deg of ours | 18 -> 2 |
| first_in_line | 10/10 | 0 | none | 67 |
| congestion | 0/3 | 0 | count only vehicles ahead of our bumper going our way | 3 -> 0 |
| night | 10/10 | 0 | none | 108 |

## CAN bus findings (verified in Task 3)

- `vehicle_speed` is km/h (divide by 3.6 for m/s), checked against the distance between
  consecutive ego poses.
- `yaw_rate` is deg/s, left (counter-clockwise) positive.
- `longitudinal_accel` is m/s^2, braking negative.
- `brake_pressed` is "brake pedal value > 0" (true in 29% of samples). `brake_switch` takes
  the values 1, 2 and 4 and is unused.
- A sample more than 0.5 s from any CAN message has no CAN data; CAN-based tags then return
  nothing for it.

## Tags

### at_intersection
- Meaning: the ego is inside a junction.
- Rule: the ego position is in a `road_segment` with `is_intersection = true`, AND in a
  `lane_connector` polygon, AND in no `lane` polygon.
- Data: map expansion (road_segment, lane_connector, lane) and the ego pose.
- Known limits: `is_intersection` is true for every road segment in singapore-hollandvillage
  and singapore-queenstown, so the flag alone means "on a road" there; hence the lane
  connector requirement. Waiting on the approach lane before a junction is not
  `at_intersection` (that is `first_in_line`'s job).
- Measured precision: 1/10 judged correct by the owner. 6 of the 9 wrong hits are one
  position in scene-1100: the ego stands still (speed 0) at the mouth of a junction, which
  the map already counts as inside the intersection segment and on lane connectors; the
  other wrong hits (scene-0103, -0796, -0916) are moving at 3.4-11.8 m/s. No number in the
  data separates them from the one correct hit: depth inside the intersection polygon is
  2.3 m for the correct hit and 1.2-5.3 m for the wrong ones, and the correct hit also lies
  inside a `TURN_STOP` stop-line area, like 7 of the wrong ones. A speed limit would remove
  the scene-1100 cluster but is not what "inside a junction" means (cars stop inside
  junctions to turn). So the rule is unchanged and its known weakness is that the map's
  intersection segments reach back over the approach; treat this tag as "near or in a
  junction".

### pedestrian_in_path
- Meaning: a pedestrian is ahead in our path.
- Rule: a pedestrian-group box centre with 3.5 <= x <= 20 m and |y| <= 2.5 m. x is
  measured from the ego origin, the rear axle; the front bumper is about 3.4 m ahead of it.
- Data: 3D annotations, ego pose.
- Known limits: path is a straight corridor, not the lane or the planned route; on a curve
  or a wide road it can miss or over-include.
- Measured precision: 9/10 judged correct by the owner. The wrong hit was a pedestrian at
  x = 0.38 m, y = 2.39 m: beside the car, not ahead of it (the corridor started at the rear
  axle). Adjusted once: the corridor now starts at x = 3.5 m (was any x > 0). On the judged
  sample this removes the 1 wrong hit and keeps all 9 correct ones (their nearest
  pedestrians were at x >= 8.0 m); on mini 53 -> 52 hits.

### pedestrian_on_crosswalk
- Meaning: a pedestrian is on a marked crosswalk near the ego.
- Rule: a pedestrian-group box centre inside a `ped_crossing` polygon, within 30 m of the ego.
- Data: 3D annotations, map expansion (ped_crossing).
- Known limits: box centre only; no check that the pedestrian is crossing rather than
  standing; annotation or map offsets of a metre can flip it.
- Measured precision: 2/2 judged correct by the owner; 8 of the 10 sampled hits were
  skipped (`?`) as not decidable from the CAM_FRONT image (the rule looks 30 m in every
  direction, the image only forward), so this rests on 2 hits.

### cyclist
- Meaning: a person riding a bicycle is near.
- Rule: a `vehicle.bicycle` box with attribute `cycle.with_rider`, within 30 m of the ego.
- Data: 3D annotations.
- Known limits: ridden motorcycles also carry `cycle.with_rider`; they are excluded here
  (they count as motor vehicles). Anyone pushing a bike is not counted.
- Measured precision: 1/1 judged correct by the owner; 9 of 10 sampled hits were skipped
  (`?`) as not decidable from the CAM_FRONT image (the rule looks 30 m in every direction).
  One judged hit is not enough to call it measured.

### stopped
- Meaning: the ego is standing still.
- Rule: speed < 0.5 m/s.
- Data: CAN `vehicle_speed` (km/h, divided by 3.6).
- Known limits: needs CAN data; the image cannot prove it. Says nothing about why it stopped.
- Measured precision: 9/9 judged correct by the owner (1 skipped), comparing with the image
  1 s earlier.

### turning_left / turning_right
- Meaning: the ego is turning to that side while moving.
- Rule: yaw rate >= 0.1 rad/s (about 6 deg/s) on the left (positive) or right (negative),
  and speed >= 1 m/s.
- Data: CAN `yaw_rate` (deg/s, left positive, converted to rad/s) and `vehicle_speed`.
- Known limits: also fires on a gentle curve or a lane shift, not only junction turns; the
  image cannot prove it.
- Measured precision: turning_left 10/10, turning_right 9/9 (1 skipped) judged correct by
  the owner. All 16 turning_right hits are in one scene (scene-0916, a car park).

### hard_braking
- Meaning: the ego brakes hard.
- Rule: strongest deceleration within 0.5 s of the sample <= -3.0 m/s^2, and the brake pedal
  is pressed.
- Data: CAN `longitudinal_accel` (m/s^2), `brake` pedal.
- Known limits: only 3 samples on mini reach -3.0 m/s^2 (all around -3.0 to -3.05); the
  threshold is deliberately not lowered to get more hits. The image cannot prove it.
- Measured precision: 3/3 judged correct by the owner (all 3 hits, all in scene-0103).

### rain
- Meaning: it is raining.
- Rule: the scene description contains a word starting with "rain" (regex `\brain`,
  case-insensitive, so "rain", "Rain" and "rainy" match but "train" and "terrain" do not),
  after removing the phrase "after rain".
- Data: scene description.
- Known limits: description-based, so every sample of a scene gets the tag even if the
  rain pauses. No mini scene describes falling rain, so the tag has 0 hits on mini: a data
  limit, not a bug.
- Measured precision: 0/10 judged correct by the owner. Every hit was scene-1094, described
  "Night, after rain": the road is wet but it is not raining. Adjusted once: "after rain" no
  longer counts (was: any word starting with "rain"). This removes all 10 wrong judged hits;
  on mini 40 -> 0 hits.

### ego_lane_change
- Meaning: the ego moved into a different lane.
- Rule: the lane polygon containing the ego changes between consecutive samples and the new
  lane is not a successor of the old one in the map's connectivity. `detail` records whether
  the matching turn signal was on.
- Data: map expansion (lane, connectivity), ego pose, CAN turn signals.
- Known limits: needs the ego to be in a lane in both samples (not in a junction or car park);
  only 1 hit on mini.
- Measured precision: 1/1 judged correct by the owner (the only hit).

### cut_in
- Meaning: another vehicle moves into the ego's lane ahead.
- Rule: a motor vehicle that within the last 3 s (up to 6 earlier samples), seen in the
  current ego frame, was more than 2.0 m from the ego centreline and now has |y| <= 1.0 m,
  0 < x <= 30 m, and a heading within 30 deg of the ego's. Windows containing an
  `ego_lane_change` are skipped.
- Data: 3D annotations (tracks by instance), ego pose, map (for the lane-change exclusion).
- Known limits: a vehicle that cuts in at a sharp angle (more than 30 deg off our heading
  at the moment it reaches our lane) is missed. Only 2 hits remain on mini, both from one
  car in scene-0103.
- Measured precision: 2/18 judged correct by the owner (all 18 hits judged). The 16 wrong
  hits were crossing or oncoming traffic passing through our lane ahead, with headings 42 to
  156 deg off ours (lateral_from 5.4-28.3 m); the 2 correct ones were a car pulling out in
  front of us at 27 and 18 deg. Adjusted once: a heading check was added (vehicle heading
  within 30 deg of the ego's; before, no heading check). On the judged sample this removes
  16 of 16 wrong hits and keeps 2 of 2 correct ones; on mini 18 -> 2 hits.

### first_in_line
- Meaning: the ego waits first at a stop line.
- Rule: speed < 0.5 m/s, a stop line 0-15 m ahead and within 3 m sideways, and no motor
  vehicle centre between the ego and the line (x from 2 m to the line, |y| <= 1.75 m).
- Data: CAN speed, map expansion (stop_line), 3D annotations.
- Known limits: on mini the corridor check never decided anything. nuScenes stop lines are
  areas the car stands on, and every stopped sample with a stop line ahead has its centroid
  1.4 to 4.27 m ahead of the rear axle (41 hits at 1.4 m, 3 at about 2.5 m, 23 at 4.0-4.27 m),
  inside or just past the car's own length (front bumper about 3.4 m). The corridor (x from
  2 m to the line) cannot then hold another vehicle's centre, so the check rejected 0 of the
  106 stopped samples: on mini the tag equals "stopped with a stop-line area under or just
  ahead of the car". Our car stopped second in a queue never occurs on mini, so the queue
  check is covered by unit tests only. The stop line is located by its centroid. Any stop
  line type counts; traffic-light state is unknown.
- Measured precision: 10/10 judged correct by the owner. This confirms the map + CAN part
  (stopped at a stop line); it says nothing about the "no vehicle in between" part, which
  never had a case to decide.

### congestion
- Meaning: slow traffic with many vehicles ahead.
- Rule: speed < 2.0 m/s, no stop line within 15 m ahead, and at least 3 motor vehicle centres
  with 3.5 <= x <= 30 m (ahead of our front bumper), |y| <= 5.5 m, and a heading within
  30 deg of the ego's.
- Data: CAN speed, 3D annotations, map expansion (stop_line).
- Known limits: the "no stop line ahead" test reuses the |y| <= 3 m lateral limit of
  `first_in_line`. No mini sample has slow traffic queued ahead of us, so the tag has 0
  hits on mini.
- Measured precision: 0/3 judged correct by the owner. All three hits (scene-1100, ego
  stopped at a junction) counted oncoming cars (headings -153 to -158 deg off ours), two of
  them beside the ego (x = 0.19 and 1.04 m). Adjusted once: count only vehicles ahead of our
  front bumper going our way (x >= 3.5 m and heading within 30 deg; before, any x > 0 and
  any heading). This removes all 3 wrong hits; on mini 3 -> 0 hits. The fix was never tuned
  to create hits.

### night
- Meaning: the front camera sees a dark scene.
- Rule: mean grey level (0-255) of the CAM_FRONT image, shrunk to at most 64x64, below 90.
- Data: the CAM_FRONT image file.
- Known limits: the threshold 90 sits in a gap in mini's data (night samples are at most 83.5
  except 13 lit-street samples of scene-1094 at 93.4-102.7; day samples are at least 93.2),
  so the margin is thin and may not carry to other data. Tunnels or heavy overcast can
  trigger it.
- Measured precision: 10/10 judged correct by the owner.

## What the data cannot support

- Traffic-light state: nuScenes has no signal state, so "waiting at a red light" cannot be
  told from "waiting in a queue".
- Rain: the only mini scene that mentions rain is "after rain" (wet road, not raining), so
  there is nothing to test a rain rule against; the rule has 0 hits on mini.
- Recall: there is no ground truth for what the tags missed. Owner review measures precision
  (how many tagged samples are right), not recall.
