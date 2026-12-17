# Driving Scenario Miner — Week 4 Design: Curated vs Random Training Data, VLM Tags

Date: 2026-12-17
Status: approved by the owner (2026-12-17)

## Intent

Week 4 is the last roadmap item. It links the scenario work to **model performance**
and ties every trained model to **the exact data it was trained on**, the two things
weeks 1–3 could not show. It serves both MotifDrive applications:

- **Data Analyst (Scenario Mining):** "link scenarios to model performance", curation,
  hard-case mining, CLIP/VLM tagging measured against a human-checked reference.
- **MLOps Engineer:** experiment tracking and a model registry (the posting names
  MLflow), each model tied to its dataset version; orchestration; CI for ML; serving a
  model on limited hardware.

Two parts:

1. **Curated vs random training data.** Train a small model to predict the car's next
   move from one front-camera picture plus the car's current speed and turn rate. Train it on a *curated* subset and on a *random*
   subset of the same size, test on scenes neither saw, and report the difference with
   its spread and broken down by scenario.
2. **VLM tags vs rule tags.** A small open vision-language model (VLM), run locally on
   the owner's GPU, answers yes/no for the tags a single picture can show. Its answers
   are measured against the owner's week 2 judgements and against new owner judgements
   on the pictures where the VLM and the rules disagree.

## Success and failure (the owner's criteria)

- **An honest null result is a success** if it is explained well. "Curated and random
  perform about the same on 10 scenes" is a valid outcome. (Owner, 2026-12-17.)
- Week 3's criteria carry over: it fails if it **looks staged**, or if an interviewer
  **can't see it in two minutes** without reading code.

Consequences for the design:

- **The comparison is fixed before any result is seen:** model, metric, budget, folds,
  repeats and the curation rule are written in this document and pinned in code. After
  results exist, none of them changes. If a bug is found, the fix and the before/after
  numbers are both reported.
- **No tuning until curated wins.**
- **Every number is reproducible:** re-running with the same seeds gives identical
  numbers, and each MLflow run names the snapshot, code and labels that produced it.

## The two-minute demo

```
scenario-miner train-compare
  snapshot v2 (code 213165d) · 2,342 front frames · 10 scenes · labels next-move-v1
  budget 400 frames · 5 scene folds · 20 repeats · logistic regression on CLIP + speed + yaw rate
  state only (no picture)  0.xx ± 0.0x
                 balanced accuracy (mean ± sd over repeats)
  random         0.xx ± 0.0x
  curated        0.xx ± 0.0x      difference +0.0x (95% interval −0.0x … +0.0x)
  secondary: ablation vs curated   no_dedup +0.0x (…)  no_balance −0.0x (…)  no_rare +0.0x (…)
  secondary: C = 0.1 / 10           difference +0.0x (…) / +0.0x (…)   same conclusion: yes
  by scenario:   night  intersection  pedestrian_in_path  stopped ...
  MLflow: http://localhost:5000/#/experiments/<id>   model registered: next-move v1

scenario-miner vlm-report
  model <name>@<revision> · prompt <hash> · 404 front pictures
  agreement with owner on judged rule hits:  night 10/10 · rain 2/10 · ...
  where VLM and rules disagree (owner-judged): rules right n/40 · VLM right m/40
```

Numbers above are placeholders. The README gets the real recorded output and an MLflow
screenshot.

## Goals

- `train-compare` runs the whole pre-registered comparison as a **Prefect flow**
  (visible on the week 3 dashboard) and logs every fit to **MLflow**.
- Each MLflow run records: snapshot version, code fingerprint, git commit, label
  version, embedder identity, selection method (curated/random), seed, fold, budget, and
  the metrics. The fitted model is saved as an artifact.
- After the comparison, one final model (the winning selection method, or *curated* on a
  tie, trained on all 10 scenes at the same budget) is registered in the **MLflow model
  registry** as `next-move`, with the snapshot version in its tags.
- `vlm-tag` runs the VLM over the 404 front keyframes in a GPU-only Docker service and
  stores answers in the existing `tags` table (`source = 'vlm'`).
- `vlm-report` prints the agreement numbers above.
- README results section, design-decisions entries with "Say it" lines, and roadmap tick.

## Non-goals

- Training a perception model or fine-tuning CLIP or the VLM.
- Predicting continuous trajectories; five discrete moves are enough.
- Running the VLM in CI (GitHub's runners have no GPU).
- Kubernetes, model serving endpoints, ONNX/TensorRT export.
- Improving the rule tags (week 2 is closed; disagreements are reported, not fixed).

## Anti-goals

- Changing any pre-registered choice after seeing results.
- Hiding that the training set is small: the README states 10 scenes, the spread, and
  that the result may not generalise.
- Calling VLM answers "ground truth"; only owner judgements are.
- The pipeline sending nuScenes pictures to any outside service. (The only pictures that
  leave the machine are the ~40 judging sheets the owner's coding assistant views as
  second judge, as in weeks 2 and 3.)

## Constraints

- **Data:** nuScenes mini, 10 scenes. 404 labelled front keyframes plus 1,938 unlabelled
  front sweeps (~12 Hz). CAN bus exists for all 10 scenes.
- **Hardware:** i5-10300H, 32 GB RAM, GTX 1650 Ti with 4 GB. The main Docker image is
  CPU-only torch. Docker on this machine can see the GPU (checked with `--gpus all`).
- **Everything local:** no outside accounts, all ports bound to 127.0.0.1.
- **Commits:** the owner's no-reply email, no AI attribution. nuScenes images, judging
  files and model weights are never committed.

## Approaches considered (tracking and registry)

**Chosen: A. MLflow in Docker Compose.** An `mlflow` service (pinned image, web page at
http://localhost:5000) stores runs and the model registry. Training runs as a Prefect
flow. The VLM gets its own GPU-only service and image.

Why A over the others (owner asked for this to be recorded):

- **B. Results as files only** (a JSON per run, named after the snapshot). Simplest,
  but it covers none of the posting's "experiment tracking / model registry" line,
  which is the part of the MLOps posting only week 4 can cover. Comparing runs, or
  answering "which data trained this model?", would mean opening files by hand instead
  of one click.
- **C. Hosted tracker** (Weights & Biases, ClearML cloud). Good dashboards, but it needs
  an outside account, sends data off the owner's PC, and the README links break if the
  account lapses. That conflicts with the project's local-only rule and with "an
  interviewer can rebuild this".
- **A's cost:** one more service and a second web page to keep running. Accepted,
  because that page is exactly what an interviewer clicks.

Other choices the owner made:

- **Model target:** predict the car's next move (not the scenario tags). Labels come
  from the CAN bus, so the ~1,900 unlabelled sweeps can be used, which is what makes
  selection matter (a budget well below the pool). It is also closest to MotifDrive's
  camera-only end-to-end driving. Predicting the tags was rejected: only 404 frames,
  and the model would learn the rules' known mistakes.
- **VLM runs locally on the GPU** (not the Claude API, not the CPU). Free, no pictures
  leave the PC, reproducible with a pinned model revision, and a model-serving-on-
  limited-hardware story. The API would be stronger but costs money, sends pictures
  out, and depends on a hosted model that can change. CPU would take hours.

## Part 1: Curated vs random

### Training frames

- All CAM_FRONT frames of the 10 scenes: keyframes (already embedded) plus sweeps.
- Sweeps get CLIP vectors through the week 3 embedding cache (about 3 minutes once).
  They are stored in a new table, `training_frames`, not in `frames`, so search,
  coverage, snapshots and every week 1–3 count stay unchanged.
- Each sweep inherits the scenario tags of the nearest keyframe of its scene. Keyframes
  are 0.5 s apart, so every sweep is within about 0.25 s of one; `train-compare` prints
  how many frames inherited tags and how many carry none.
- The dataset is defined by **snapshot v2's scenes**. A dataset fingerprint (hash of the
  sorted frame tokens + label version) is logged with every run.

### Labels: the next move (`next-move-v1`)

For each frame at time t, from CAN `vehicle_monitor` over the window t … t + 1.5 s
(speed and yaw rate, units as in `can_bus.py`), first match wins:

1. **stop:** speed at t + 1.5 s below `STOPPED_SPEED` (0.5 m/s, reused from week 2).
2. **turn_left / turn_right:** mean yaw rate in the window at or beyond `TURN_YAW_RATE`
   (0.1 rad/s, reused), sign gives the side, while moving at least `TURN_MIN_SPEED`.
3. **slow_down:** speed drops by at least 1.0 m/s over the window.
4. **keep_going:** everything else.

Frames with no CAN message within 0.5 s of t or of t + 1.5 s (`MAX_GAP_US`), or with a
missing message in the window, are dropped and counted per scene. *Changed at the data
check, before any training:* `vehicle_monitor` is 2 Hz with microsecond jitter, so about
half of all consecutive gaps are 500,000–510,000 µs; a strict "gap > 0.5 s" rule dropped
1,937 of 2,342 frames. A gap therefore means a missing message: consecutive messages more
than 0.75 s apart (`MAX_MESSAGE_GAP_US`, 1.5× the period). Only about 250 gaps are real
holes (> 0.9 s). There is no pose-based fallback: one label definition only. *Builder's calls:* window
length, the 1.0 m/s drop, and the class order are checked on the real data before any
training (class counts per scene printed and recorded), and then frozen. If a class has
fewer than 30 frames in total, or appears in fewer than 2 scenes (with scene-level folds
such a class can never be both trained on and tested), it is merged as documented (e.g.
turn_left + turn_right → turn) **before** any model is trained. *Applied at the data
check:* turn_right occurs only in scene-0916 (92 frames), so turn_left and turn_right are
merged into `turn`; the stored labels keep left/right.

### Model and metric

- **Input (owner's decision):** the 512-number CLIP vector of the front picture plus the
  car's current speed (m/s) and yaw rate (rad/s) from CAN at time t, as real end-to-end
  driving models also receive the vehicle's own state. A picture alone cannot show speed,
  so scores would sit near chance and the comparison would mostly measure noise. The two
  state numbers are standardised on the training subset only.
- **Model:** multinomial logistic regression (scikit-learn) with class-balanced weights
  and fixed regularisation (C = 1.0). No tuning. Small, fast on CPU, and easy to explain.
- **Baseline (pre-registered):** the same model on speed and yaw rate alone, trained on the
  random subsets, reported next to the main results so a reader can see how much the
  picture adds.
- **Metric:** balanced accuracy (mean recall over classes), because "keep going"
  dominates and plain accuracy would reward always predicting it. Macro-F1 is also
  logged.

### Experiment design (pre-registered)

- **Folds:** 5 folds of 2 scenes each, fixed by sorted scene name. Every scene is a test
  scene exactly once, and train and test never share a scene.
- **Budget:** 400 training frames per fit (from roughly 1,800 available per fold).
- **Repeats:** 20 seeds. Each seed draws a random subset and a curated subset; both are
  trained and tested on the same fold.
- **Random:** uniform sample of 400 from the fold's training pool.
- **Curated:**
  1. Drop near-duplicates: frames whose CLIP cosine to the last kept frame of the same
     scene is at least the snapshot's cut-off (0.99), the week 3 rule extended to sweeps.
  2. Balance across the next-move classes: take an equal share per class, all frames of
     a class if it has fewer than its share, and fill the remainder uniformly.
  3. Within a class, prefer frames carrying rarer scenario tags: weight = 1 / frequency
     of the frame's rarest tag in the training pool, and frames with no tag count as one
     more "tag" (`none`) with its own frequency. Sampling is weighted, without
     replacement, by the seed.
- **Reported:** mean ± sd of balanced accuracy over the 20 × 5 runs for each method;
  the paired difference (curated − random, same seed and fold) with a 95% bootstrap
  interval; and balanced accuracy per scenario tag on the test frames carrying it (only
  tags with at least 30 tagged test frames across folds; the tags below the floor are
  listed, not hidden).
- **Secondary analyses (owner's decision, 2026-12-17, fixed before any result):**
  - *Curation ablation:* three more methods, each the curated rule with one step
    removed: `curated_no_dedup` (skip step 1), `curated_no_balance` (skip step 2;
    weighted sampling by rare-tag weight over the whole pool), `curated_no_rare` (skip
    step 3; uniform within a class). Same budget, seeds and folds. Each is reported as
    mean ± sd and as a paired difference from full `curated` with a 95% bootstrap
    interval, which shows which step matters.
  - *Sensitivity check, not tuning:* the main comparison (random vs curated) is rerun
    with C = 0.1 and C = 10. Reported: the difference and interval for each C, and
    whether the interpretation is the same for C ∈ {0.1, 1, 10}. C = 1.0 stays the
    primary result; C is never chosen by its test score.
  - Both are labelled secondary in the output and README. With 10 scenes, more
    comparisons raise the chance that one looks good by luck, so none of them can change
    the primary conclusion or the registered model.
- **Interpretation rule, written now:** if the 95% interval of the difference includes
  0, the README says "no measurable difference at this data size".

### MLflow

- Experiment `curated-vs-random`. One parent run per `train-compare` invocation; one
  child run per fit (primary, state-only, ablation and sensitivity fits: 1,000 on the real
  run).
- Child runs log parameters (`method`, `seed`, `fold`, `C`, `n_train`) and metrics only;
  no per-fit model files.
- Final model: retrained on all 10 scenes at the same budget with seed 0, logged and
  registered as `next-move` with tags `snapshot_version`, `dataset_fingerprint`,
  `label_version`, `code_fingerprint`, `selection_method` and `selection_reason`. The
  method follows the interpretation rule: if the 95% interval excludes 0, the better
  method; if it includes 0, curated, with `selection_reason = "no measurable difference;
  curated is smaller-redundancy by construction"`.
- Storage: SQLite backend and file artifacts in a named Docker volume (`mlflow-data`).
  `docker compose down -v` deletes it; rerunning `train-compare` recreates every run
  with identical numbers. The README's MLflow link is for a local run and says so.

## Part 2: VLM tags vs rule tags

### Which tags

Only tags one picture can show: `night`, `rain`, `at_intersection`,
`pedestrian_in_path`, `pedestrian_on_crosswalk`, `cyclist`, `congestion`,
`first_in_line`. Motion tags (stopped, turning, braking, lane change, cut-in) are left
out, and the README says why.

### The model

- A small open VLM that fits in 4 GB, chosen by a short timed check of two or three
  candidates on about 10 pictures (fits in memory, seconds per picture, sensible
  answers). The choice and the check's numbers go in the design decisions doc.
- Pinned by model name **and** exact revision (commit hash), so a rerun uses the same
  weights. Weights cache in a named volume, never committed.
- Runs in a separate `vlm` Compose service (profile `vlm`) with GPU access. Its image is
  built from the same Dockerfile with a build argument that installs CUDA torch and the
  `vlm` extra (transformers etc.), so the package is not duplicated. It writes `tags`
  rows to the project's Postgres over the Compose network and mounts the data folder
  read-only, like `api`. The main image and CI stay CPU-only.

### Prompting and storage

- One prompt per picture asks all eight questions and requests JSON with yes/no per tag.
  Each question defines its tag in plain words matching the week 2 rule definitions
  (e.g. "a pedestrian ahead of the car, within about 20 m and inside its lane"). The
  prompt is frozen (its hash is in the version) before the full run and before any
  judging; a changed prompt is a new version, and both are reported.
  Unparseable output is retried once; still unparseable is stored as "unknown" and
  counted.
- Stored in `tags` with `source = 'vlm'` and `version = '<model>@<rev8>+p<prompthash8>'`.
  `detail` keeps the raw answer. Rule tags are untouched.
- Re-running with the same version skips pictures already answered (resumable, like
  week 1 indexing).

### Measurement

1. **Against the owner's week 2 judgements** (`.superpowers/tag-check/judging.md`, one
   line per hit: `- #i <scene> <sample_token>: y|n|?`, under a `## <tag>` heading): for
   the judged hits of the eight tags, VLM yes/no against the owner's y/n. `?` lines are
   excluded, and the number judged per tag is printed next to every figure (some tags
   have only 1–3 judged hits).
2. **On disagreements:** across the 404 pictures, collect pictures where the VLM and the
   rules disagree on a tag. Sample up to 40 (stratified by tag, fixed seed). The owner
   judges them on contact sheets as in week 2; Claude (the owner's coding assistant)
   judges them blind as a second annotator, as in weeks 2 and 3; disagreements between the two are listed for the owner to re-check; the
   owner's answers are final. Reported: how often the rules were right and how often
   the VLM was right on these pictures.
3. **Overall agreement** between VLM and rules per tag on all 404 pictures (no ground
   truth; reported as agreement only).

The owner's judging (about 40 pictures, roughly 15 minutes) pauses the build, like week 2.

## CLI and services

- `scenario-miner embed-training-frames` (also run automatically by `train-compare`).
- `scenario-miner train-compare [--budget 400 --seeds 20]`: defaults are the
  pre-registered values.
- `scenario-miner vlm-tag` (runs in the `vlm` service), `scenario-miner vlm-report`.
- New Compose services: `mlflow` (127.0.0.1:5000), `vlm` (profile `vlm`, GPU).

## CI and tests

- Unit tests: label rules on synthetic CAN series; curated and random selection
  (budget respected, near-duplicates dropped, balance, determinism by seed); folds never
  share scenes; MLflow logging against a temporary local store; VLM answer parsing and
  storage with a fake model; report numbers on a hand-made fixture.
- A CI step runs `train-compare` end to end on fixture data with a tiny budget, the fold
  count as a parameter (CI uses 2 folds), and MLflow writing to a temporary local store
  (no MLflow server in CI).
- The VLM and the real comparison run only locally; their recorded output goes in the
  README.

## Docs

- README: "Training data experiment" and "VLM tags" sections with recorded output, the
  MLflow screenshot (owner supplies it), the honest interpretation, and limits.
- `docs/design-decisions.md`: a week 4 section with each decision, trade-off, measured
  numbers, and "Say it" lines.
- Roadmap: week 4 ticked.

## Builder's calls (changeable)

- Sweep tag inheritance within 0.25 s.
- Label window 1.5 s, slow-down drop 1.0 m/s, class order; all checked on data, then
  frozen before training.
- Logistic regression with C = 1.0 and class-balanced weights.
- Budget 400, 5 folds, 20 seeds.
- MLflow storage backend.
- Candidate VLMs for the timed check.
