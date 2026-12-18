# Stage 1 · Find the moment

## Pipeline and runtime

We chose CLIP ViT-B/32 because it can compare text with images and lets us encode the footage once. PyAV samples at 2 fps using presentation timestamps relative to the clip start. We save one normalized 512-dimensional vector per padded full frame, its clip ID and its timestamp. A separate process ranks frames by cosine similarity to the query. For timing questions, it also checks the order of events within each clip.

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

CLIP returned the bus at 17.5 s, suggesting that naming it rewarded its presence. Scoring only the pedestrian found 49 s for both “before” and “after”, so the first fix ignored order. To restore order without training another model, we reused the saved vectors to estimate when the bus and bicycle crossings ended (23 s and 35.5 s). The cyclist was briefly visible again near 38 s, which illustrates why the three-second buffer helped here.

![V2 similarity curves for the bus, bicycle and pedestrian. The eligible interval starts at 38.5 s and the selected frame is at 49 s.](results/timeline.png)

**Why 49 s?** The red SUV briefly hides the walker, so the sightings at 40 s and 49 s may be one continuous walk. From 38.5 s onward, **V2, 49 s** ranked highest and we verified leftward movement by inspecting the adjacent frames.

## Limits and related work

We wrote the timing rules by hand. A three-second wait can skip a short action, and the system always returns a frame. On the [reversed question](docs/EVALUATION.md#order-checks) it selected 12.5 s with no matching walker. To explore alternatives to fixed rules, we reviewed [Hendricks et al. (2018), MLLC](https://aclanthology.org/D18-1168/) for learning which events provide context and [Lei et al. (2021), Moment-DETR](https://proceedings.neurips.cc/paper_files/paper/2021/hash/62e0973455fd26eb03e91d5741a4a3bb-Abstract.html) for predicting time spans. We did not run either model.
