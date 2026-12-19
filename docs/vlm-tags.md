# VLM tags

*Part of [Driving Scenario Miner](../README.md). All numbers are measured on nuScenes mini.*

Can a small open vision-language model (VLM), running on the laptop's 4 GB GPU, tag the
pictures as well as the rules? It answers yes or no for the eight tags one picture can show:
`night`, `rain`, `at_intersection`, `pedestrian_in_path`, `pedestrian_on_crosswalk`,
`cyclist`, `congestion` and `first_in_line`. Motion tags (stopped, turning, hard braking,
lane change, cut-in) need speed or several frames, so they are left out.

```bash
docker compose --profile vlm run --rm vlm scenario-miner vlm-tag   # GPU service, ~2 h for 404 pictures
docker compose run --rm pipeline scenario-miner vlm-report
```

`vlm-report` reads my judging files from `.superpowers/` (local, never committed,
like all nuScenes images and judging sheets). Real output:

```
model Qwen/Qwen3.5-0.8B@2fc06364 · prompt 83a913fc · 404 front pictures
agreement with human judgements on rule hits: night 10/10 · rain 10/10 · at_intersection 7/10 · pedestrian_in_path 1/10 · pedestrian_on_crosswalk 0/2 · cyclist 1/1 · congestion 3/3 · first_in_line 0/10
VLM and rules say the same on: night 313/404 · rain 404/404 · at_intersection 279/404 · pedestrian_in_path 351/404 · pedestrian_on_crosswalk 265/404 · cyclist 362/404 · congestion 378/404 · first_in_line 338/404
pictures x tags where VLM and rules disagree: 542
where VLM and rules disagree (human-judged): rules right 29/40 · VLM right 11/40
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

**Three measurements.** VLM answers are not ground truth; my judgements by eye are the reference.

1. **Against the week 2 judgements** (line 2). These are the pictures where the rules fired
   (some under the earlier `rules-v1`), which I judged in week 2, so they only measure
   the precision of rule hits. Where I judged most hits wrong (rain 0/10, congestion
   0/3, at_intersection 1/10), the VLM agrees by saying no. Where the hits were right
   (first_in_line 10/10, pedestrian_in_path 9/10), it mostly says no and disagrees.
2. **Overall agreement with the rules** (line 3), on all 404 pictures. No ground truth, so
   this is agreement only. Rain agrees 404/404 because both say no everywhere.
3. **Where the VLM and the rules disagree** (line 5). Of 542 (picture, tag) disagreements,
   40 were sampled, stratified by tag with a fixed seed, and drawn on contact sheets
   (`scripts/vlm_sheets.py`). I judged them blind to which side said yes. An AI model
   (Claude) judged the same 40 blind and independently as a second judge; we agreed on 38
   of 38 where both gave a yes/no (the model answered "can't tell" on 2 that I marked yes).
   My answers are final.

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
