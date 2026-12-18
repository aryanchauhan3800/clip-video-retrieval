# Stage 1 · Find the moment

## Pipeline and runtime

PyAV samples each video at 2 fps using presentation timestamps relative to the clip start. CLIP ViT-B/32 encodes each padded full frame as a normalized 512-dimensional vector. Search compares the query with the saved vectors and returns one frame. For timing questions it first estimates when the reference events occur in each video.

On an Apple M2 using MPS, the two clips yielded **240 indexed frames** from 3,600 decoded frames. The [index](results/index.json) occupied **497,116 bytes** and took **8.583 s** to build, or **12.979 s** including model loading. [Median warm latency](results/search.json) was **8.473 ms** per query across 50 searches, including text encoding and ranking.

## Why sample at 2 fps?

| FPS | Frames | Index bytes | Build time | Full query | Action only | Temporal | Order pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 120 | 249,436 | 7.162 s | 11/20 | 13/20 | 18/20 | 3/3 |
| **2** | **240** | **497,116** | **8.583 s** | **10/20** | **12/20** | **18/20** | **3/3** |
| 4 | 480 | 992,476 | 11.486 s | 8/20 | 10/20 | 15/20 | 2/3 |

Temporal search matched 18 of 20 questions at both 1 and 2 fps. We chose **2 fps** to halve the gap between frames and reduce the chance of missing brief actions. At 4 fps the index doubled again and hits fell on these clips. Build times exclude model loading. An order pair counts when temporal search gets both directions right.

## Which search method worked best at 2 fps?

After viewing both videos, we wrote and labeled **20 development questions** before comparing the methods. A [hit](docs/EVALUATION.md) requires the correct clip and a time inside a labeled window. Temporal search added six hits over action-only search, all on timing questions. Performance on unseen footage remains unknown.

| Method | Scene or action | Timing | Total hits |
|---|---:|---:|---:|
| Full query | 8/10 | 2/10 | 10/20 |
| Action only | 8/10 | 4/10 | 12/20 |
| Temporal search | 8/10 | 10/10 | **18/20** |

## Q05 · Finding the pedestrian

> Show a pedestrian walking left across the foreground after the bus and bicycle are gone.

CLIP picked the bus at 17.5 s, suggesting that naming the bus rewarded its presence. Scoring just the pedestrian returned 49 s for both “before” and “after”, so that fix ignored order. We scored the bus and bicycle separately and estimated that their crossings ended at 23 s and 35.5 s. A three-second buffer put the first eligible frame at 38.5 s.

![V2 similarity curves for the bus, bicycle and pedestrian. The eligible interval starts at 38.5 s and the selected frame is at 49 s.](results/timeline.png)

**Why 49 s?** The red SUV briefly hides the walker, so the sightings at 40 s and 49 s may be one continuous walk. We kept the top-ranked frame at **V2, 49 s** because the walker is fully visible and neighboring frames confirm leftward movement after both foreground crossings.

## Limits and related work

The parser and timing thresholds are hand-written. Stage 1 always returns a frame, even for the [reversed question](docs/EVALUATION.md#order-checks) with no clear earlier walker. We reviewed [MLLC](https://aclanthology.org/D18-1168/) for learning event context and [Moment-DETR](https://proceedings.neurips.cc/paper/2021/file/62e0973455fd26eb03e91d5741a4a3bb-Paper.pdf) for predicting time spans. Neither model was run.
