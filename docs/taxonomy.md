# Scenario taxonomy (rules-v1)

Fourteen tags, each computed per sample (a 2 Hz keyframe) by a small rule in
`src/scenario_miner/tags/rules.py`. Every number below lives in
`src/scenario_miner/tags/thresholds.py`. Coordinates are in the ego frame: x forward, y left,
metres. "Motor vehicle" means car, truck, bus, trailer, construction or emergency vehicle, or a
motorcycle with a rider; parked vehicles (attribute `vehicle.parked`) never count.

Counts on nuScenes mini (404 samples): at_intersection 128, pedestrian_in_path 53,
pedestrian_on_crosswalk 140, cyclist 49, stopped 106, turning_left 33, turning_right 16,
hard_braking 3, rain 40, ego_lane_change 1, cut_in 18, first_in_line 67, congestion 3,
night 108.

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
- Measured precision: pending owner review

### pedestrian_in_path
- Meaning: a pedestrian is ahead in our path.
- Rule: a pedestrian-group box centre with 0 < x <= 20 m and |y| <= 2.5 m.
- Data: 3D annotations, ego pose.
- Known limits: path is a straight corridor, not the lane or the planned route; on a curve
  or a wide road it can miss or over-include.
- Measured precision: pending owner review

### pedestrian_on_crosswalk
- Meaning: a pedestrian is on a marked crosswalk near the ego.
- Rule: a pedestrian-group box centre inside a `ped_crossing` polygon, within 30 m of the ego.
- Data: 3D annotations, map expansion (ped_crossing).
- Known limits: box centre only; no check that the pedestrian is crossing rather than
  standing; annotation or map offsets of a metre can flip it.
- Measured precision: pending owner review

### cyclist
- Meaning: a person riding a bicycle is near.
- Rule: a `vehicle.bicycle` box with attribute `cycle.with_rider`, within 30 m of the ego.
- Data: 3D annotations.
- Known limits: ridden motorcycles also carry `cycle.with_rider`; they are excluded here
  (they count as motor vehicles). Anyone pushing a bike is not counted.
- Measured precision: pending owner review

### stopped
- Meaning: the ego is standing still.
- Rule: speed < 0.5 m/s.
- Data: CAN `vehicle_speed` (km/h, divided by 3.6).
- Known limits: needs CAN data; the image cannot prove it. Says nothing about why it stopped.
- Measured precision: pending owner review

### turning_left / turning_right
- Meaning: the ego is turning to that side while moving.
- Rule: yaw rate >= 0.1 rad/s (about 6 deg/s) on the left (positive) or right (negative),
  and speed >= 1 m/s.
- Data: CAN `yaw_rate` (deg/s, left positive, converted to rad/s) and `vehicle_speed`.
- Known limits: also fires on a gentle curve or a lane shift, not only junction turns; the
  image cannot prove it.
- Measured precision: pending owner review

### hard_braking
- Meaning: the ego brakes hard.
- Rule: strongest deceleration within 0.5 s of the sample <= -3.0 m/s^2, and the brake pedal
  is pressed.
- Data: CAN `longitudinal_accel` (m/s^2), `brake` pedal.
- Known limits: only 3 samples on mini reach -3.0 m/s^2 (all around -3.0 to -3.05); the
  threshold is deliberately not lowered to get more hits.
- Measured precision: pending owner review

### rain
- Meaning: it is raining.
- Rule: the scene description contains the word "rain" (case-insensitive).
- Data: scene description.
- Known limits: description-based, so every sample of the scene gets the tag even if the
  rain pauses; it is one scene on mini (40 samples), so it says nothing about rain in general.
- Measured precision: pending owner review

### ego_lane_change
- Meaning: the ego moved into a different lane.
- Rule: the lane polygon containing the ego changes between consecutive samples and the new
  lane is not a successor of the old one in the map's connectivity. `detail` records whether
  the matching turn signal was on.
- Data: map expansion (lane, connectivity), ego pose, CAN turn signals.
- Known limits: needs the ego to be in a lane in both samples (not in a junction or car park);
  only 1 hit on mini.
- Measured precision: pending owner review

### cut_in
- Meaning: another vehicle moves into the ego's lane ahead.
- Rule: a motor vehicle that within the last 3 s (up to 6 earlier samples), seen in the
  current ego frame, was more than 2.0 m from the ego centreline and now has |y| <= 1.0 m and
  0 < x <= 30 m. Windows containing an `ego_lane_change` are skipped.
- Data: 3D annotations (tracks by instance), ego pose, map (for the lane-change exclusion).
- Known limits: v1 is suspected to include crossing traffic (lateral_from 10-28 m while the
  ego is stopped), which is not a cut-in; pending owner judgements.
- Measured precision: pending owner review

### first_in_line
- Meaning: the ego waits first at a stop line.
- Rule: speed < 0.5 m/s, a stop line 0-15 m ahead and within 3 m sideways, and no motor
  vehicle centre between the ego and the line (x from 2 m to the line, |y| <= 1.75 m).
- Data: CAN speed, map expansion (stop_line), 3D annotations.
- Known limits: when the stop line is about 1.4 m ahead the corridor check is empty by
  construction, so the tag is then close to "stopped with a stop line right ahead". The stop
  line is located by its centroid. Any stop line type counts; traffic-light state is unknown.
- Measured precision: pending owner review

### congestion
- Meaning: slow traffic with many vehicles ahead.
- Rule: speed < 2.0 m/s, no stop line within 15 m ahead, and at least 3 motor vehicle centres
  with 0 < x <= 30 m and |y| <= 5.5 m.
- Data: CAN speed, 3D annotations, map expansion (stop_line).
- Known limits: the "no stop line ahead" test reuses the |y| <= 3 m lateral limit of
  `first_in_line`. Only 3 samples on mini.
- Measured precision: pending owner review

### night
- Meaning: the front camera sees a dark scene.
- Rule: mean grey level (0-255) of the CAM_FRONT image, shrunk to at most 64x64, below 90.
- Data: the CAM_FRONT image file.
- Known limits: the threshold 90 sits in a gap in mini's data (night samples are at most 83.5
  except 13 lit-street samples of scene-1094 at 93.4-102.7; day samples are at least 93.2),
  so the margin is thin and may not carry to other data. Tunnels or heavy overcast can
  trigger it.
- Measured precision: pending owner review

## What the data cannot support

- Traffic-light state: nuScenes has no signal state, so "waiting at a red light" cannot be
  told from "waiting in a queue".
- Rain beyond one scene: only one mini scene mentions rain, so there is nothing to test a
  rain rule against; any rain claim is that one scene.
- Recall: there is no ground truth for what the tags missed. Owner review measures precision
  (how many tagged samples are right), not recall.
