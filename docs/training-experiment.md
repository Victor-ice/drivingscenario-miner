# Training data experiment

*Part of [Driving Scenario Miner](../README.md). All numbers are measured on nuScenes mini.*

Does a curated training set beat a random one of the same size? One command runs the whole
comparison as a Prefect flow (`train_compare`, on the dashboard at http://localhost:4200) and
logs every fit to MLflow. It trains on the latest snapshot, so run the
[pipeline demo](pipeline.md) first:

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
[docs/design-decisions.md](design-decisions.md#training-data-and-vlm-tags-week-4-with-the-numbers-measured-on-nuscenes-mini).

**The comparison was fixed before any result was seen.** Everything below was written in the
[week 4 design](superpowers/specs/2026-12-17-week4-design.md) and
[plan](superpowers/plans/2026-12-17-week4.md) and pinned in code before the first fit,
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

![MLflow parent run of train-compare: the recorded metrics (random 0.602, curated 0.580, state only 0.612, difference -0.022 with interval -0.039 to -0.006) and the start of the lineage tags](img/mlflow-metrics.png)

![The same run's parameters (budget 400, 5 folds, seeds 0-19, cut-off 0.99, logistic regression C=1.0, final method random, seed 0, 400 frames), lineage tags (label version, code and training-code fingerprints, git commit, embedder) and the registered model next-move v1](img/mlflow-params-tags.png)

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
