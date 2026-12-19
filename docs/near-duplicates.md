# Near-duplicates

*Part of [Driving Scenario Miner](../README.md). All numbers are measured on nuScenes mini.*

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
per similarity band as side-by-side images (kept local, like all nuScenes images). I
judged each pair: does frame B show anything new compared with A? The rule set in advance:
the cut-off is the lowest band edge from which every band has at least 90% "nothing new".

| Similarity band | "Nothing new" |
| --- | --- |
| 0.90–0.93 | 2 / 7 (1 can't tell) |
| 0.93–0.95 | 6 / 8 |
| 0.95–0.97 | 7 / 8 |
| 0.97–0.99 | 5 / 8 |
| 0.99–1.00 | 7 / 8 |

**No band met the 90% rule.** I chose the closest band, 0.99 and above, at 7 / 8
(88%). This is my choice, not the rule's result. The honest finding
is that whole-image CLIP similarity is a **weak near-duplicate signal**: the shares do not
rise steadily with similarity (5 / 8 at 0.97–0.99, lower than 7 / 8 at 0.95–0.97). The
likely reason is the one search showed in week 1: a small change, such as a pedestrian
stepping out, barely moves a vector that describes the whole frame. Eight pairs per band is
also a small sample, so each share is a rough estimate.

An AI model judged the same 40 pairs blind as a second judge. On the first pass they agreed
on 25 of 40: I had counted any visible change as "something changed", while the model
asked whether B adds anything for training. I then re-judged every pair with the training
question. Most of my changes moved to the model's answer, but not all: at least 4 pairs that
we had both first called "something changed" became "nothing new" for me while the model
kept "something changed". Agreement went from 25 of 40 to 32 of 39. The table shows my
final answers.
