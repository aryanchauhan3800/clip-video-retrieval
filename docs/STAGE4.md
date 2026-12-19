# Stage 4 · Finding the right moment

**18/24 → 22/24 → 24/24** on the same four clips. The first four gains came from position and motion checks. Two more came from checking interactions. All four absent requests stayed rejected. We kept the first 20 judgments and [added four](../evaluation/stage4.json) after viewing the footage. These are development results on familiar questions. Only the [offline scorer](../evaluate_stage4.py) reads labels.

[Stage 3 comparison](../results/stage4/comparison.csv) · [First four improvements](../results/stage4/changes.jpg) · [Last two changes](../results/stage4/interaction.jpg) · [Final four](../results/stage4/new-queries.jpg) · [Posture sequences](../results/stage4/transitions.jpg)

## Results with new questions

The [broader search](GENERALIZATION.md) kept all 24 answers and improved 7/15 to 15/15 on questions used for debugging. It scored 9/16 on a separate test written after freezing the code. Both sets use the same videos. The sections below trace the earlier development steps.

## What went wrong

CLIP ranks candidate frames. For supported phrases, hand-written English rules choose which positions or movements to check using Grounding DINO boxes in saved previews. The initial position and motion checks tested up to five separated candidates. Other requests start with Stage 3 verification. IDs, filenames and fixed answers play no role.

| Request | Observation and change |
|---|---|
| Q21 · left of SUV | Stage 3 rejected five candidates around 39–41 s. At V2, 40.5 s the pedestrian is on the right. Using the full frame preserves the SUV. Comparing boxes found the pedestrian on the left at **49 s**. |
| Q22 · crossing before cyclist | At V2, 16.5 s the bus has yet to cover the lift. We require motion and overlap before the estimated cyclist appearance at 28.5 s. Nearby detections locate the lift, visible at 18 s, when the bus obscures it at **19 s**. Overlap approximates depth. |
| Q23 · upright with bag | The order check rejected V1 at 59.5 s. Ranking across clips with a four-second lookback found the V4 bag near the customer’s feet at 35 s and against their upper body at **38 s**. Strap contact remains uncertain. |
| Q13 and Q24 | Q13 moved from standing at V4, 44 s to rising at **9.5 s**, between seated at 9 s and upright at 10 s. Q24 stayed at **V3, 54.5 s**. The walker moves left toward the table where someone in blue was present a second earlier. The exact arrival is uncertain. |

**Decision.** We accepted the suggestion to check neighboring frames and added a [reverse-order test](../results/stage4/replay.json). The 9–10 s and 35–38 s excerpts matched forward and returned `NOT_FOUND` backward. These diagnostics reuse indexed features and original motion crops and are excluded from accuracy.

## Two further changes

We tried comparing the request with a description that names the visible objects but omits the action. Used alone on 14 eligible queries, this lost one hit. We kept it for shortlisting objects on surfaces and handoffs, then checked nearby frames. [Experiment details](INTERACTIONS.md) · [Before and after](../results/stage4/interaction.jpg)

- **Q06.** The backpack was visible at V1, 14.5 s, just outside a review window. At **52 s** the cropped pattern scored better and the bag stayed in place on the black bench.
- **Q19.** V4, 11 s shows the right table too early. Contrast lifted the reach from rank 15 to 6. At **51.5 s** their hands meet over the table. One second before and after, their hands are apart. This cannot prove an item changed hands.

The [other 22 answers](../results/stage4/interaction/comparison.csv) stayed identical. Renaming clips and queries, reversing query order and shifting all times by 7.25 s preserved every decision and shifted every match accordingly. Search had no videos or labels. Crowds, camera motion and wording remain risks. Q12 at V3, 53.5 s remains borderline.

## Measuring the detector bottleneck

Apple M2 with CLIP on MPS and Grounding DINO on four CPU threads. Both builds produced identical 44,994,073-byte indexes with 480 frames at 2 fps, two motion crops, 224 px CLIP inputs and previews up to 768 px. Detector inputs were at most 512 px. Decoding, encoding and writing took 31.40 s for Stage 3 and 28.88 s for Stage 4, or 36.44 and 32.73 s including model loading. One build each, unchanged algorithm.

| Run | Launch to first answer | First pass after loading | Warm median | Warm p95 |
|---|---:|---:|---:|---:|
| [Submitted Stage 3](../results/stage4/baseline/measurements.json) | 11.87 s | 23.11 s | 571.1 ms | 1,274.2 ms |
| [Before interaction checks](../results/stage4/interaction/before/measurements.json) | 9.00 s | 30.70 s | 31.5 ms | 69.6 ms |
| [With interaction checks](../results/stage4/measurements.json) | 8.38 s | 41.19 s | 32.1 ms | 81.4 ms |
| [Broader search](../results/stage4/generalization/measurements.json) | 8.15 s | 38.64 s | 32.0 ms | 342.4 ms |

Each process used local weights and identical query order. After one warm-up, we timed 72 calls over three passes, including text encoding, ranking and verification. We synchronized MPS at both boundaries. File output and rendering were excluded. System caches stayed intact. We used nearest-rank p95. First passes are single runs and sensitive to machine load.

In the initial interaction experiment, the extra checks raised first-pass detector calls from 46 to 65. Median repeat times rose from 48 to 518 ms for Q06 and 27 to 71 ms for Q19. Q06 still encodes object crops. The 96-entry cache holds raw proposals keyed by pixels, dimensions and labels. All 195 repeated detector calls hit. A fresh process starts empty. Answers and checks matched with reuse disabled. The earlier cache experiment measured [1,000.8 ms without reuse](../results/stage4/interaction/before/uncached/measurements.json) and [31.2 ms with it](../results/stage4/interaction/before/historical-cached.json) before adding interaction checks.
