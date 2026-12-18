# Stage 1 · Find the moment

## V1 · Waiting room

| Q01 · V1 · 14.5 s | Q04 · V1 · 25.5 s |
|---|---|
| ![Several rows of black benches across the waiting room](results/stage1/q01-v1.png) | ![A person in a red hat sitting on the pink bench at the back of the room](results/stage1/q04-v1.png) |
| The rows of benches identify the waiting area. | The person in the red hat is seated on the pink bench near the window. |

[All five Stage 1 results](contact_sheet.png) · [Frame credits](CREDIT.txt)

## Pipeline and runtime

We chose CLIP ViT-B/32 (openai/clip-vit-base-patch32, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`) to encode the footage once. PyAV samples at 2 fps using presentation timestamps relative to each clip’s start. We save a normalized 512-dimensional vector, clip ID and timestamp per padded full frame. A separate process ranks frames by cosine similarity to the text and checks event order for timing questions.

On an Apple M2 using MPS, we indexed **240 frames** from 3,600 decoded frames. The [index](results/index.json) occupied **497,116 bytes** and took **8.583 s** to build, or **12.979 s** including model loading. [Median warm latency](results/search.json) was **8.473 ms** over 50 searches. This includes parsing, text encoding, scoring and selection. It excludes loading the model and index. Q05 took **21.8 ms** at the median because it also encodes two reference prompts.

## Why sample at 2 fps?

| FPS | Frames | Index bytes | Build time | Full query | Action only | Temporal | Order pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 120 | 249,436 | 7.162 s | 11/20 | 13/20 | 18/20 | 3/3 |
| **2** | **240** | **497,116** | **8.583 s** | **10/20** | **12/20** | **18/20** | **3/3** |
| 4 | 480 | 992,476 | 11.486 s | 8/20 | 10/20 | 15/20 | 2/3 |

Temporal search tied at 1 and 2 fps. We chose **2 fps** to halve the sampling gap for brief actions. Each rate had a single run, and small shifts near label boundaries can change a hit. At 4 fps, S08 returned [30.27 s](results/predictions.csv), just before the [30.5 s window](evaluation/windows.json). These results do not establish that higher rates generally hurt accuracy. Build times exclude model loading. An order pair requires both directions to match.

## Which search method worked best at 2 fps?

After viewing both videos, we wrote and labeled **20 development questions** before comparing the methods. A [hit](docs/EVALUATION.md) requires the correct clip and a time inside a labeled window. Temporal search added six hits over action-only search, all on timing questions. Performance on unseen footage remains unknown.

| Method | Scene or action | Timing | Total hits |
|---|---:|---:|---:|
| Full query | 8/10 | 2/10 | 10/20 |
| Action only | 8/10 | 4/10 | 12/20 |
| Temporal search | 8/10 | 10/10 | **18/20** |

## Q05 · Finding the pedestrian

> Show a pedestrian walking left across the foreground after the bus and bicycle are gone.

| [Full query](results/full-query.json) · V2 · 17.5 s | [Temporal search](answers.json) · V2 · 49 s |
|---|---|
| ![The white bus fills the foreground at 17.5 seconds](results/stage1/q02-v2.png) | ![The pedestrian is visible to the left of the red SUV at 49 seconds](results/stage1/q05-v2.png) |
| The full query returned the same bus frame as Q02. | The walker is visible to the left of the red SUV after the bus and cyclist cleared the foreground. |

CLIP picked the bus at 17.5 s. If naming the bus rewarded its presence, removing the reference words should move the top match away from it. The result shifted to the pedestrian at 49 s, but reversing “after” to “before” still gave 49 s. To enforce order without retraining, we reused the saved vectors to estimate the bus and bicycle end times (23 s and 35.5 s) and added a three-second wait for departures.

![V2 similarity curves for the bus, bicycle and pedestrian. The eligible interval starts at 38.5 s and the selected frame is at 49 s.](results/timeline.png)

**Why 49 s?** Among frames from 38.5 s onward, the top match was **V2 at 49 s**. The red SUV briefly hides the walker, so the sightings at 40 s and 49 s may be one continuous walk. We checked leftward movement by eye in adjacent frames. The code does not track people or verify direction.

**Order test.** In a [synthetic replay](docs/EVALUATION.md#order-checks) excluded from the hit counts, we placed the same walk on both sides of the crossings. Action-only search returned 1 s for both directions. Temporal search returned **1 s for “before” and 61 s for “after”**.

## Limits and related work

The timing rules are hand-written. A fixed wait can skip brief actions. Stage 1 always returns a frame, so the [reversed query](results/order-check.json) produced a false match at 12.5 s. We reviewed [Hendricks et al. (2018), MLLC](https://aclanthology.org/D18-1168/) for learning event context and [Lei et al. (2021), Moment-DETR](https://proceedings.neurips.cc/paper_files/paper/2021/hash/62e0973455fd26eb03e91d5741a4a3bb-Abstract.html) for predicting time spans as alternatives to fixed rules. Neither model was run.
