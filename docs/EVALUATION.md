# Stage 1 evaluation

[Brief notes](STAGE1.md) · [Reproduction commands](https://github.com/aryanchauhan3800/clip-video-retrieval/blob/7749374af4f599ede640e8ca34fb94776ec1c3a9/README.md#reproduce-the-stage-1-results) · [All predictions](../results/predictions.csv) · [Run summaries](../results/comparison.json)

## What counts as a hit?

We inspected the supplied footage, then wrote [20 development queries and time windows](../evaluation/windows.json) before running the comparison. The two clips are familiar and some queries share events. We reviewed the five supplied questions and the replay separately. Neither contributes to the 20-question totals.

- A hit needs the expected video and a timestamp in any labeled interval, including its start and excluding its end. Approximate windows can omit valid alternatives near the boundaries.
- S01-S10 cover scenes and actions. T01-T10 require timing. A pair counts only if both answers hit for T01/T02, T03/T04 or T08/T09.
- Each of three methods used the same index at each of 1, 2 and 4 fps. That gives 180 predictions. Full query scores the original text. Action only drops the timing clause for supported before/after phrasing. Temporal search also handles “once” and checks reference times.

## What search can access

[The CLI](https://github.com/aryanchauhan3800/clip-video-retrieval/blob/7749374af4f599ede640e8ca34fb94776ec1c3a9/main.py) imports [retrieval](https://github.com/aryanchauhan3800/clip-video-retrieval/blob/7749374af4f599ede640e8ca34fb94776ec1c3a9/retrieval.py) and [temporal](https://github.com/aryanchauhan3800/clip-video-retrieval/blob/7749374af4f599ede640e8ca34fb94776ec1c3a9/temporal.py). [The evaluator](https://github.com/aryanchauhan3800/clip-video-retrieval/blob/7749374af4f599ede640e8ca34fb94776ec1c3a9/evaluate.py) imports search and passes only IDs and text to search, then compares predictions with labels. The V2 replay lives in the evaluator.

We copied the three runtime modules, the saved index and the supplied queries into a clean folder. With cached model weights and no videos, labels, evaluator or previous outputs in that folder, a separate search process reproduced the five [saved answers](https://github.com/aryanchauhan3800/clip-video-retrieval/blob/7749374af4f599ede640e8ca34fb94776ec1c3a9/answers.json) including scores.

## Ranking

- **Frames.** Use each displayed frame's PTS times its time base, relative to the stream start or the first displayed timestamp when no start is available. Skip pre-roll. Take the first frame at or after each sampling point and retain its actual time. Both supplied streams start at zero.
- **Features.** Fit each entire frame inside 224 × 224 pixels with padding. This keeps the edges visible but leaves few pixels for distant objects. Stage 1 uses one normalized float32 embedding per frame. No tiles or crop experiments contributed to these results.
- **Reference events.** Split simple expressions such as “A after B” and “Before B, A”. Score each reference separately per clip. Smooth cosine scores with triangular weights reaching zero at ±1 s. The peak must rise at least 0.01 above the 20th percentile. Keep samples at or above that percentile plus 20% of the rise. Join gaps of up to 3 s and keep the group containing the strongest peak.
- **Selection.** Require every reference in the same clip. Search strictly before the earliest start or after the latest end. For departure wording, wait at least 3 s after that end. Choose each clip's best eligible target, then rank clips with the [weighted score](https://github.com/aryanchauhan3800/clip-video-retrieval/blob/7749374af4f599ede640e8ca34fb94776ec1c3a9/README.md#input-and-output). If no clip qualifies, use the best target alone and mark the fallback in the trace. Repeated appearances can fool this single-interval rule.

## Review of supplied answers

The [contact sheet](https://github.com/aryanchauhan3800/clip-video-retrieval/blob/7749374af4f599ede640e8ca34fb94776ec1c3a9/contact_sheet.png) shows one model-selected frame per [question](../evaluation/stage1-queries.json). These are visual checks. We did not substitute hand-picked timestamps.

| ID | Clip and time | Visible evidence |
|---|---|---|
| Q01 | V1 · 14.5 s | Multiple rows of benches in a waiting room. |
| Q02 | V2 · 17.5 s | The white bus is passing through the near lane. |
| Q03 | V2 · 30.5 s | The rider is visible at the left edge. The position between parked cars is clearer at 34.5 s. |
| Q04 | V1 · 25.5 s | One person is already sitting on the pink bench by the window. The later arrival is also a valid example. |
| Q05 | V2 · 49 s | Frames at 48, 49 and 50 s show leftward motion. We interpreted “gone” as cleared from the foreground. A bus is visible on the distant road. |

## Order checks

The [full sentence](../results/full-query.json) returned the same bus for Q02 and Q05. The [action-only control](../results/action-only.json) changed Q05 and kept Q01-Q04 unchanged. Reversing the [time relation](../results/order-queries.json) distinguishes two failure modes.

| Check | Action only, before / after | Temporal, before / after |
|---|---|---|
| Original clip | [49 s / 49 s](../results/order-action-only.json) | [12.5 s / 49 s](../results/order-check.json) |
| Synthetic replay | 1 s / 1 s | 1 s / 61 s |

The earlier 12.5 s selection is a **false match**. The [trace](../results/order-trace.json) shows an earlier search window, but no matching foreground walker is visible there. The system neither rejects absent targets nor verifies motion direction. A cyclist briefly reappears around 38 s after the estimated interval ends at 35.5 s. A fixed wait helps here and can exclude fast follow-up actions elsewhere.

For the replay, the evaluation script copies the last fifth of the regularly sampled 2 fps V2 vectors (12 seconds) to the beginning of an in-memory copy. The same walk then occurs on either side of the crossings. This V2-specific diagnostic tests order sensitivity. It never changes the saved index, hits or submitted answers.

## Timing and errors

The runs used an Apple M2 with 8 GB RAM, MPS, Python 3.12.14 and cached [CLIP weights](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). Each sampling rate was measured once. Build time includes decoding, sampling, encoding and writing the index. [Initialization](../results/index.json) is separate. The normal and comparison 2 fps indexes had identical vectors and timestamps.

The [warm benchmark](../results/search.json) ran in a separate process. After one warm-up pass, ten passes over the five supplied prompts gave 50 individual timings. They cover parsing, text encoding, transfer to CPU, scoring and selection. They exclude loading, JSON I/O and graphics. Q05 used three text prompts and took 21.837 ms at the median.

At 2 fps, S03 retrieved a parking lot for an indoor ATM and S10 found the bus in full view instead of at the edge. At 4 fps, S08 returned 30.27 s, just outside a window beginning at 30.5 s. The lower 4 fps result on these clips does not establish a general accuracy penalty.
