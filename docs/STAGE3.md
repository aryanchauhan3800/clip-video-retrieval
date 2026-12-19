# Stage 3 experiments · First review

This records the initial rejection and speed experiments through `a5af30d`. The [second review](OBJECT_CHECKS.md) covers the current default, its additional cost and a separate six-question test.

[Brief notes](../NOTES.md) · [20 supplied queries](../results/stage3/fast/comparison.csv) · [10 new queries](../results/stage3/fresh/comparison.csv) · [Replay tables](../results/stage3/study/)

## What counted as correct

We kept the [Stage 2 time windows](../evaluation/stage2.json), added [seven judgments](../evaluation/stage3.json) and saved all 20 Stage 2 predictions in commit `0d5b248`. We labeled an event present if we could see it in at least one of the four videos. To count as correct, a returned frame must have the right video and a time in a labeled interval, including its start and excluding its end. A correct rejection also earns one hit. A genuine event with the wrong timestamp is a timing error. We count it separately from a genuine request rejected as absent.

| Split | Present | Absent | Stage 2 correct | Original verifier | Faster verifier |
|---|---|---|---:|---:|---:|
| Calibration | Q02, Q03, Q05, Q07, Q11 | Q14, Q16 | 5/7 | 7/7 | 7/7 |
| Original evaluation | Q01, Q04, Q06, Q08, Q09, Q10, Q12, Q13, Q15, Q17, Q19 | Q18, Q20 | 8/13 | 10/13 | 10/13 |
| New wording and combinations | H01, H03, H05, H07, H09 | H02, H04, H06, H08, H10 | 5/10 | 7/10 | 7/10 |

The initial verifier was frozen in `ffc5f78`. By the speed study we had seen the 13 original evaluation results, so we treated them as regression checks. We inspected the footage, wrote ten [questions](../evaluation/fresh-queries.json) and separate [labels](../evaluation/fresh-labels.json), then committed them in `be52677` before searching. We selected the speed settings on the original seven and froze the code in `064b3ce`. We ran each method once on the new ten without adjusting the settings afterward. All splits use the same four one-minute clips. The labels are our visual judgments and the examples share scenes. These results cannot estimate reliability on new cameras.

## Why a high score can be wrong

The gym cyclist request scored 0.3393 and the real outdoor rider scored 0.3215. A cutoff low enough to retain that rider also keeps the false match. We maximized balanced presence accuracy on seven questions, breaking ties toward retaining more genuine requests. [Cutoffs and scores](../results/stage3/fast/metrics.json)

| Method on the supplied 20 | Rejected absent / 4 | Lost present / 16 | Correct / 20 | What we learned |
|---|---:|---:|---:|---|
| Always return the best frame | 0 | 0 | 13 | Even an absent request has a highest score. |
| Raw peak ≥ 0.36432, rounded here | 4 | 15 | 5 | A global score threshold costs too many genuine matches. |
| Peak ≥ 2.895 standard deviations, rounded | 3 | 13 | 5 | A convincing scene can stand out even if the requested object is missing. |
| First verifier, up to five full previews | 4 | 0 | 17 | A second prompt and localized checks help with missing objects and wrong colors. |
| Faster verifier, at most two smaller previews | 4 | 0 | 17 | Fewer detector calls retained the score. One timestamp changed. |

### Words, boxes and color

The CLIP ranker keeps the original scene and detail prompts. The verifier separately asks for the main subject. We compared three shared templates against the same shortlist on the calibration set. The photo template scored 7/7 with four calls. A bare noun scored 7/7 with six. The video template scored 6/7 with five. On the indoor cyclist, its best-ranked frame was just 0.032 below the noun peak, compared with 0.082 using the photo template. That change admitted a false cyclist. [Template measurements](../results/stage3/study/probe.json)

The [Grounding DINO paper](https://arxiv.org/abs/2303.05499) describes detecting objects specified by text. We chose it because a box lets us inspect the color of a particular item. BLIP was an alternative for captioning or image–text scoring. We have no measured BLIP run, so we make no performance comparison. On this Mac the detector runs on CPU to limit the temporary memory used by deformable attention on MPS. We tested lower resolution. We did not benchmark half precision.

For Q16, the white coach drew a 0.875 school bus score in the first 512-pixel preview. The top box contained no bright yellow pixels. For Q07, the top hydrant box lacked red, but a second box scored 0.165 and had 18% red pixels. Keeping multiple boxes in a single detector call helped. Removing the whole color requirement allowed Q16 and Q18 through, reducing the result to 15/20. Removing the neighbor check changed none of the 20 answers. We have no measured accuracy gain from that check here.

## Where we saved time

[All trials by split](../results/stage3/study/trials.csv) use the same ranked candidates. We replayed cached box evidence at [768 pixels](../results/stage3/study/evidence.json) and [512 pixels](../results/stage3/study/full.json) through the same decision function as live search. Calls below are the number required by normal inference. Exhaustive collection itself costs five calls per query.

| Change | Detector calls / 20 | Correct | Observation |
|---|---:|---:|---|
| Original policy | 33 | 17 | Allows five costly checks per query. |
| Stop after rank one / rank two | 15 / 20 | 16 / 16 | Both lose the sign in Q15. |
| Limit original policy to two calls | 20 | 16 | The original rule still needed a third call on Q15. |
| Early decisions alone | 17 | 17 | Skip clearly inconsistent subjects and some prominent uncolored matches. |
| Smaller previews alone | 34 | 17 | Less work per call, with a second attempt for Q08. |
| Early decisions and two calls, 768 pixels | 11 | 17 | Retains the original times. |
| Early decisions and one call, 512 pixels | 8 | 16 | The first Q08 preview falls just below the box cutoff. |
| Selected policy, 512 pixels | 12 | 17 | Q08 uses the second preview. Q15 passes a cheap third check. |

Across 35 calibration previews, the median detector call including JPEG decode and any resize fell from 1,016 ms at 768 to 536 ms at 512. The probe ran the smaller size first within each question, with one warm-up. Each detector call checks up to ten boxes on one preview. Eight questions invoked the detector. The other twelve used only CLIP and the inexpensive checks.

**Q08** moved from 53.5 to 44.5 s. The smaller image gave the first dispenser proposal 0.1492 and the next frame 0.1559, on opposite sides of 0.15. The silver dispensers are visible in both [frames](../results/stage3/Q05-Q08.jpg). **Q15** reached its third-ranked sign at 50 s with a subject gap of 0.031 and prominence of 1.85. The two-call limit leaves cheap checks available on later candidates.

## Timing and reproduction

We rotated the execution order of all three methods for each question and repetition on the same Apple M2. CLIP used MPS and the detector used CPU. Each method warmed up on two queries, then answered all 20 three times. The [paired report](../results/stage3/study/paired.json) includes all 60 measurements per method. Individual times include parsing, text encoding, ranking, any preview decoding and verification. They exclude model and index loading, writing files and the optional overlay pass.

| Policy | Median ms | Mean ms | 95th percentile ms | Detector calls per 20 |
|---|---:|---:|---:|---:|
| Stage 2 | 29.3 | 55.6 | 237.2 | 0 |
| Original Stage 3 | 1,132.6 | 1,956.2 | 5,397.9 | 33 |
| Faster Stage 3 | 258.9 | 535.3 | 1,706.1 | 12 |

The median improved by a factor of **4.4**. The per-pass medians for the original verifier were 1,111.0, 1,185.7, 1,089.8 ms. The faster version recorded 254.1, 182.5, 272.8 ms. Eight queries still use one or two box calls, which makes the mean and upper tail important. The table uses the nearest-rank 95th percentile.

**Why earlier numbers differ.** The [first interleaved pass](../results/stage3/study/paired-single.json) measured 1,025.0 and 180.0 ms. The separate CLI runs each used one full warm-up pass and one timed pass. Those medians were [16.7 ms for Stage 2](../results/stage3/no-rejection.json), [1,833.8 ms for the original verifier](../results/stage3/original/search.json) and [40.6 ms for the new verifier](../results/stage3/fast/search.json). The runs differed in scheduling and warm-up. Machine load varied. Use the three-pass comparison above for the speed claim.

**CPU-only search** on the same Mac and the same saved index produced identical JSON. Its [separate 20-query repeat](../results/stage3/study/cpu.json) measured a 38.2 ms median, 355.4 ms mean and 1,112.8 ms 95th percentile. This measures search with both models on CPU. The evaluator’s CPU may differ.

**Rebuild check.** A clean local clone of the frozen runtime at `064b3ce` installed [the pinned requirements](../requirements.txt) in a new Python 3.12 environment using cached packages and model assets. Indexing and searching ran as separate processes. The [rebuild](../results/stage3/study/rebuild.json) took 29.2 s plus 14.0 s for model load. The [initial run](../results/stage3/index.json) took 96.3 s plus 57.6 s for loading. Both indexes contained 480 frames and occupied 44,994,073 bytes. We made no indexing changes between these runs. The times illustrate variability. Both produced the same 20 optimized answers.

[The isolated test](../check_stage3.py) also replaces all identifiers, reverses the query order, moves the saved index and runs search in a temporary directory containing no footage, labels, answer files or evaluation code. All 20 outputs agreed after mapping IDs back. A separate test deletes a synthetic video and blocks calls to the decoder during search. Absent answers have exactly the ID and status keys. [Reproduction commands](../README.md#replay-the-evaluation)

## How stable were the decisions?

We varied each of seven decision thresholds independently by −20%, −10%, +10% and +20%, keeping the other six fixed. [All 28 replays](../results/stage3/study/sensitivity.csv) used only the supplied 20. All four absent requests remained rejected. Scores ranged from **15 to 17**.

- Raising the ordinary box cutoff to 0.165 or 0.18 lost both the hydrant and dispensers. The hydrant box actually scored 0.164559.
- Raising the prominence requirement by 10% or 20% lost the sign. Decreasing the 0.04 gap limit by 10% lost the dispensers. Decreasing it by 20% also changed the backpack time, which offset a loss in the total. This is why the table reports lost matches separately.
- The strong-gap, high-confidence box, minimum color share and early rejection variations preserved the total. This small test covers the numerical decision thresholds. It does not sweep every image processing parameter.

## Ten new questions

[Overview](../results/stage3/fresh/overview.jpg) · [Before and after](../results/stage3/fresh/comparison.csv) · [Decision evidence](../results/stage3/fresh/search.json)

Both verifiers produced identical answers. Detector calls fell from 23 to 10. Stage 2 found all five genuine targets but also returned all five false matches. Stage 3 retained four genuine targets and rejected three false matches. It correctly rejected the yellow bench, indoor hydrant and green SUV. The lockers, red SUV, chair rows and walker matched. We checked the walk at 50.5 s against neighboring frames. The person moves left across the front of the chairs.

| Error | Visual check | What happened |
|---|---|---|
| H01, missed red knit hat | The cap is visible above the rear pink bench at V1, 55 s. | The parser picked “knit” as the noun. Neither checked box met the raised confidence requirement. |
| H04, false dog | V3 at 34 s shows people and chairs. | The separate overlay marked a person. The second candidate was only 0.0105 below the best dog score anywhere, so it passed without a box. Even an absent subject has a best-scoring frame. |
| H06, false shopping cart | V4 at 10 s shows a snack table and people. | The overlay marked the table. The score stood 2.40 standard deviations above the mean with a 0.0252 subject gap. The shortcut passed it. The original verifier also accepted a weak 0.306 box. |

We used these mistakes to develop the [object checks](OBJECT_CHECKS.md). The 7/10 above remains the first result. Later runs on H01–H10 are development comparisons.

## Chair-rise experiment

**Q13 · Separate prototype.** On a separate local branch, `codex/q13-temporal` at `94ddfc3`, a prototype associated nearby person boxes across frames and checked upward movement, height gain and foot stability. The fifth-ranked frame at 9.5 s was the only rise. Reversing the track or holding either pose fixed failed the check. A 23-second shift moved the answer equally. This is one diagnostic on a known example. The Stage 3 code still returns 44 s and counts it as a miss. A later study should include sitting down, entering and leaving across more videos.

## Proposed CLIP fine-tuning

**We deferred training because of the assessment deadline and the small amount of labeled footage.** All Stage 3 results use the original CLIP weights. Any benefit from fine-tuning remains untested.

### What a matching embedding means

The idea was to make the text “car” and an image of a car produce similar numbers. CLIP already trains its image and text encoders together using contrastive learning. Within a batch, it rewards a higher cosine similarity for each real image–caption pair than for mismatched pairs. It learns in both directions, from text to image and from image to text. See [Radford et al., Section 2.2 and Figure 3](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf#page=3).

The example uses **illustrative three-number vectors**. We calculated the similarities below from those values. Stage 3 uses 512 numbers per embedding.

| Input | Illustrative embedding | Cosine similarity to the text “car” |
|---|---|---:|
| Text “car” | `[0.80, 0.20, 0.50]` | 1.0000 |
| Image of a car | `[0.81, 0.19, 0.51]` | 0.9999 |
| Image of a dog | `[0.10, 0.90, 0.20]` | 0.4025 |

The car image wins because its vector points in almost the same direction as the text vector. The coordinates can differ. If every car image had exactly the same vector, a later search for “a red car” could never rank a red car above a blue one using those vectors alone.

### Why hard negatives might help

A hard negative is an incorrect example that looks convincing. In Q16, Grounding DINO gave the white coach a [school bus score of 0.875](../results/stage3/search.json) on the first preview. The box contained no bright yellow pixels, so the color check rejected it. For other ambiguous objects we [compared alternative labels on the crop](OBJECT_CHECKS.md) during search. These checks illustrate which distinctions a future training set could emphasize.

A car and a dog are easy to tell apart. We would give the model harder choices within each training batch.

| Request | Matching example | Hard negative | Detail to learn |
|---|---|---|---|
| A yellow bus | A yellow bus passing parked cars | A white bus on a similar road | Color |
| A person cycling | A rider pedaling | A person walking beside a bicycle | Action |
| A person getting up | A seated person rising | A person already standing | Change over time |

For the chair example, we would compare short sequences in order. A single frame can show a standing person without showing how they got there. We would test that temporal change separately so we could tell which part of the system helped.

### How we would test it

1. Collect verified image–caption pairs from more cameras and locations. Reserve whole videos for evaluation before training so adjacent frames cannot appear on both sides of the split.
2. Compare frozen CLIP with two fine-tuned copies, one trained on ordinary pairs and one with hard negatives in each batch. Keep the source data, training budget, frame sampling and search logic comparable. Update both encoders and rebuild the image index for each trained model.
3. Select rejection thresholds on separate calibration videos. On untouched videos, compare false matches rejected at a similar rate of genuine matches retained. Report correct timestamps, search latency and any new errors as well.

Four one-minute clips supply many nearly identical frames. The 20 supplied questions describe searches, and some describe things that never appear. They provide few independent training pairs. We used the remaining time to test the frozen model on new questions and document both false matches and missed objects.
