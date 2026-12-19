# Stage 4 · Finding the right moment

**18/24 → 22/24** on the same four public clips and 24 questions. Four answers improved and none regressed under our local review windows. Both versions rejected all four absent requests. We kept the first 20 judgments and [added four](../evaluation/stage4.json) after viewing the footage. These are development results. Only the [offline scorer](../evaluate_stage4.py) reads labels.

[All 24 comparisons](../results/stage4/comparison.csv) · [Changes in pictures](../results/stage4/changes.jpg) · [Final four](../results/stage4/new-queries.jpg) · [Posture sequences](../results/stage4/transitions.jpg)

## What went wrong

CLIP ranks candidate frames. For supported phrases, hand-written English rules choose which positions or movements to check using Grounding DINO boxes in saved previews. We test up to five separated candidates and return the first supported moment. Other requests use Stage 3 verification. IDs, filenames and fixed answers play no role.

| Request | Observation and change |
|---|---|
| Q21 · left of SUV | Stage 3 rejected five candidates around 39–41 s. At V2, 40.5 s the pedestrian is on the right. A crop can lose the SUV. Ranking full frames and comparing boxes found the pedestrian on the left at **49 s**, at a similar height on the driveway. |
| Q22 · crossing before cyclist | At V2, 16.5 s the bus has yet to cover the lift. We require motion and overlap before the estimated cyclist appearance at 28.5 s. Nearby detections locate the lift, visible at 18 s, when the bus obscures it at **19 s**. Overlap approximates depth. |
| Q23 · upright with bag | The old order check restricted search to V1 and rejected a waiting-room frame at 59.5 s. We now rank across clips and look back up to four seconds. In V4 the bag is near the bent customer’s feet at 35 s and against their upper body at **38 s**. This cannot prove strap contact. |
| Q13 and Q24 | Q13 moved from standing at V4, 44 s to rising at **9.5 s**, between seated at 9 s and upright at 10 s. Q24 stayed at **V3, 54.5 s**. The walker moves left toward the table where someone in blue was present a second earlier. The exact arrival is uncertain. |

**Decision.** We accepted the suggestion to check neighboring frames and added a [reverse-order test](../results/stage4/replay.json). The 9–10 s and 35–38 s excerpts matched forward and returned `NOT_FOUND` backward. These diagnostics reuse indexed features and original motion crops and are excluded from accuracy. Renaming clips and queries and reversing query order preserved all 24 answers without videos or labels.

**Limits.** Q06 at V1, 14.5 s is plausible but partly obscured and outside the original window. Q12 at V3, 53.5 s remains a borderline hit. Q19 at V4, 11 s finds the table before the handoff around 51–52 s. Crowds, camera motion and unfamiliar wording can break the checks.

## Measuring the detector bottleneck

Apple M2 with CLIP on MPS and Grounding DINO on four CPU threads. Both builds produced identical 44,994,073-byte indexes with 480 frames at 2 fps, two motion crops, 224 px CLIP inputs and previews up to 768 px. Detector inputs were at most 512 px. Decoding, encoding and writing took 31.40 s for Stage 3 and 28.88 s for Stage 4, or 36.44 and 32.73 s including model loading. One build each, unchanged algorithm.

| Run | Launch to first answer | First pass after loading | Warm median | Warm p95 |
|---|---:|---:|---:|---:|
| [Submitted Stage 3](../results/stage4/baseline/measurements.json) | 11.87 s | 23.11 s | 571.1 ms | 1,274.2 ms |
| [Stage 4, reuse off](../results/stage4/uncached/measurements.json) | 8.43 s | 29.68 s | 1,000.8 ms | 5,657.3 ms |
| [Stage 4, reuse on](../results/stage4/measurements.json) | 9.36 s | 30.46 s | 31.2 ms | 62.0 ms |

Each process used local weights and identical query order. After one warm-up, we timed 72 calls over three passes, including text encoding, ranking and verification. We synchronized MPS at both boundaries. File output and rendering were excluded. System caches stayed intact. We used nearest-rank p95. Uncached pass medians ranged from 674 to 1,085 ms.

The extra checks cost time on fresh inputs. We reused raw proposals in a 96-entry memory cache keyed by exact RGB pixels, dimensions and ordered labels. All 46 first-pass detections missed the cache. All 138 repeat calls hit. Each search recomputes its decision. Answers and evidence matched with reuse on and off. Retaining pixels costs memory. New inputs, eviction or a fresh process can remove the gain.
